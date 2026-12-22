"""RepoMind admin CLI.

    uv run python -m app.cli preview https://github.com/owner/repo [--branch B] [--subdir D]

``preview`` runs ingestion up to the GitIngest digest (validation, GitHub metadata, ref
resolution, safe checkout, digest) without touching the database, then audits the digest
against the checkout on disk.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging
from app.ingestion.git_workspace import GitRunner, Workspace, checkout, ls_remote
from app.ingestion.github_client import (
    GitHubClient,
    check_repository_allowed,
    normalize_subdirectory,
    parse_github_url,
    resolve_ref,
)
from app.ingestion.gitingest_service import DigestResult, GitIngestService
from app.ingestion.languages import FileCategory, classify_file, detect_language

_LOCK_FILE_NAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "bun.lock", "bun.lockb", "poetry.lock",
    "pipfile.lock", "uv.lock", "cargo.lock", "gemfile.lock", "composer.lock", "go.sum",
}


async def _preview(url: str, branch: str | None, subdir: str | None) -> dict[str, Any]:
    settings = get_settings()
    timings: dict[str, float] = {}

    def timed(stage: str, started: float) -> None:
        timings[stage] = round(time.perf_counter() - started, 2)

    parsed = parse_github_url(url)
    tree_path = (branch,) if branch else parsed.tree_path

    started = time.perf_counter()
    async with GitHubClient(settings.github) as github:
        metadata = await github.get_repository(parsed.owner, parsed.repo)
        check_repository_allowed(metadata, settings.github)
        languages = await github.get_languages(metadata.owner, metadata.name)
    timed("metadata", started)

    # Renamed repositories report their new name; validate it like user input.
    canonical = parse_github_url(f"https://github.com/{metadata.full_name}")
    runner = GitRunner(settings.ingestion.workspace_dir)
    started = time.perf_counter()
    refs = await ls_remote(runner, canonical.clone_url)
    resolved = resolve_ref(tree_path, refs, metadata.default_branch)
    subdirectory = normalize_subdirectory(subdir) if subdir else resolved.subdirectory
    timed("resolve_ref", started)

    started = time.perf_counter()
    async with checkout(
        runner, canonical.clone_url, ref=resolved.ref, ref_type=resolved.ref_type,
        timeout_s=settings.github.clone_timeout_s, max_workspace_mb=settings.ingestion.max_workspace_mb,
    ) as workspace:
        timed("checkout", started)
        service = GitIngestService(settings.ingestion)
        started = time.perf_counter()
        digest = await service.digest(
            workspace.root, workspace.tracked_files, subdirectory=subdirectory,
            owner=metadata.owner, repo=metadata.name, ref=resolved.ref, commit_sha=workspace.commit.sha,
        )
        timed("digest", started)
        audit = await asyncio.to_thread(_audit, workspace, digest, service, subdirectory)

    return {
        "repository": metadata.full_name,
        "description": metadata.description,
        "default_branch": metadata.default_branch,
        "ref": resolved.ref,
        "ref_type": resolved.ref_type,
        "subdirectory": subdirectory,
        "commit": workspace.commit.sha,
        "commit_summary": workspace.commit.summary,
        "size_kb": metadata.size_kb,
        "github_languages": languages,
        "tracked_files": digest.tracked_file_count,
        "included_files": len(digest.files),
        "total_lines": digest.total_lines,
        "skipped_by_reason": digest.skipped_by_reason(),
        "corrections": digest.corrections,
        "timings_s": timings,
        "audit": audit,
    }


def _audit(workspace: Workspace, digest: DigestResult, service: GitIngestService, subdirectory: str) -> dict[str, Any]:
    """Check the digest against an independent walk of the checkout."""
    root = workspace.root
    prefix = f"{subdirectory}/" if subdirectory else ""
    on_disk: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in filenames:
            rel = Path(dirpath, name).relative_to(root).as_posix()
            if rel.startswith(prefix):
                on_disk.add(rel)

    included = {f.path for f in digest.files}
    skipped = {s.path: s.reason for s in digest.skipped}
    expected = {p for p in on_disk if p not in skipped}

    categories = Counter(str(classify_file(p)) for p in included)
    kept_manifest_infra = sorted(
        p for p in included if classify_file(p) in {FileCategory.MANIFEST, FileCategory.INFRA}
    )
    excluded_manifest_infra = sorted(
        p for p, reason in skipped.items()
        if reason == "excluded" and classify_file(p) in {FileCategory.MANIFEST, FileCategory.INFRA}
    )
    leaked = sorted(
        p for p in included
        if Path(p).name.lower() in _LOCK_FILE_NAMES or "node_modules/" in f"/{p}" or service.is_excluded(p)
    )

    line_mismatches = []
    for source in digest.files:
        if not source.line_numbers_exact:
            continue
        raw = (root / source.path).read_bytes()
        disk_lines = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
        if disk_lines != source.line_count:
            line_mismatches.append({"path": source.path, "disk": disk_lines, "digest": source.line_count})

    checks = [
        {
            "name": "digest file set == disk walk minus skipped files",
            "passed": included == expected,
            "missing_from_digest": sorted(expected - included)[:20],
            "unexpected_in_digest": sorted(included - expected)[:20],
        },
        {
            "name": "manifests, Dockerfiles and CI workflows are kept",
            "passed": not excluded_manifest_infra,
            "excluded": excluded_manifest_infra[:20],
        },
        {
            "name": "lock files, node_modules and excluded patterns are dropped",
            "passed": not leaked,
            "leaked": leaked[:20],
        },
        {
            "name": "line counts match the files on disk",
            "passed": not line_mismatches,
            "mismatches": line_mismatches[:20],
        },
    ]
    languages_by_lines: Counter[str] = Counter()
    for source in digest.files:
        languages_by_lines[detect_language(source.path)] += source.line_count
    return {
        "checks": checks,
        "categories": dict(categories),
        "languages_by_lines": dict(languages_by_lines.most_common(12)),
        "kept_manifest_and_infra_files": kept_manifest_infra,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"\n{report['repository']} @ {report['ref']} ({report['ref_type']}) commit {report['commit'][:12]}")
    if report["description"]:
        print(f"  {report['description']}")
    print(f"  tracked files: {report['tracked_files']}   included: {report['included_files']}   "
          f"lines: {report['total_lines']}")
    print(f"  skipped by reason: {report['skipped_by_reason']}")
    print(f"  GitIngest corrections: {report['corrections'] or 'none'}")
    print(f"  categories: {report['audit']['categories']}")
    print(f"  languages by lines: {report['audit']['languages_by_lines']}")
    print(f"  manifest/infra files kept: {len(report['audit']['kept_manifest_and_infra_files'])}")
    for path in report["audit"]["kept_manifest_and_infra_files"]:
        print(f"    - {path}")
    print(f"  timings (s): {report['timings_s']}")
    print("\n  audit:")
    for check in report["audit"]["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"    [{status}] {check['name']}")
        if not check["passed"]:
            details = {k: v for k, v in check.items() if k not in {"name", "passed"} and v}
            print(f"           {json.dumps(details)[:800]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="RepoMind admin commands")
    sub = parser.add_subparsers(dest="command", required=True)
    preview = sub.add_parser("preview", help="Check out a repository and audit its GitIngest digest")
    preview.add_argument("url")
    preview.add_argument("--branch", help="Branch, tag or commit SHA (overrides the URL's ref)")
    preview.add_argument("--subdir", help="Only ingest this subdirectory (overrides the URL's)")
    preview.add_argument("--report", type=Path, help="Write the full report as JSON")
    args = parser.parse_args(argv)

    # Repository text (emoji in commit messages, non-Latin READMEs) must not crash a
    # cp1252 Windows console or pipe.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    settings = get_settings()
    configure_logging(settings.app.log_level, json=settings.app.log_json)
    try:
        report = asyncio.run(_preview(args.url, args.branch, args.subdir))
    except AppError as exc:
        print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
        return 2
    _print_report(report)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if all(check["passed"] for check in report["audit"]["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
