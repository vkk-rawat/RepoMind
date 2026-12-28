"""RepoMind admin CLI.

    uv run python -m app.cli preview https://github.com/owner/repo [--branch B] [--subdir D]
    uv run python -m app.cli index https://github.com/owner/repo [--branch B] [--subdir D]
                                   [--full] [--inline | --wait]

``preview`` runs ingestion up to chunking (validation, GitHub metadata, ref resolution,
safe checkout, GitIngest digest, parsing, chunking, code graph) without touching the
database or the vector store. It audits the digest against the checkout on disk and checks
the chunk invariants, and exits non-zero if any check fails.

``index`` registers the repository (once) and queues an indexing job: the first one indexes
everything, later ones only what changed, and ``--full`` re-chunks and re-embeds every
file. The job goes to the Celery worker; ``--wait`` follows it until it finishes, and
``--inline`` runs it in this process instead (no worker needed).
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

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import ChunkingSettings, get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging
from app.database import crud
from app.database.models import JobStatus
from app.database.session import create_engine, create_session_factory
from app.ingestion.chunker import Chunker
from app.ingestion.git_workspace import GitRunner, Workspace, checkout, ls_remote
from app.ingestion.github_client import (
    GitHubClient,
    check_repository_allowed,
    normalize_subdirectory,
    parse_github_url,
    resolve_ref,
)
from app.ingestion.gitingest_service import DigestResult, GitIngestService
from app.ingestion.graph import build_graph, go_module_paths, graph_stats
from app.ingestion.languages import FileCategory, classify_file, detect_language
from app.ingestion.parser import parse_source
from app.ingestion.registration import register_repository, request_indexing, resolve_target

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
    structure, chunk_checks = await asyncio.to_thread(_structure, digest, settings.chunking)
    audit["checks"].extend(chunk_checks)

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
        "structure": structure,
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


def _structure(digest: DigestResult, settings: ChunkingSettings) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse, chunk and graph the digest: statistics, and the chunk invariant checks."""
    timings: dict[str, float] = {}
    started = time.perf_counter()
    parsed = {f.path: parse_source(f.text, detect_language(f.path)) for f in digest.files}
    timings["parse"] = round(time.perf_counter() - started, 2)

    started = time.perf_counter()
    chunker = Chunker(settings)
    chunk_types: Counter[str] = Counter()
    tokens: list[int] = []
    mismatched: list[dict[str, Any]] = []
    uncovered: list[dict[str, Any]] = []
    oversized: list[dict[str, Any]] = []
    for source in digest.files:
        chunks = chunker.chunk_file(source.path, source.text, detect_language(source.path), parsed[source.path])
        lines = source.text.split("\n")
        if source.text.endswith("\n"):
            lines.pop()
        covered: set[int] = set()
        for chunk in chunks:
            chunk_types[str(chunk.chunk_type)] += 1
            tokens.append(chunk.token_count)
            where = {"path": source.path, "lines": [chunk.start_line, chunk.end_line]}
            if chunk.text != "\n".join(lines[chunk.start_line - 1:chunk.end_line]):
                mismatched.append(where)
            if chunk.token_count > settings.max_tokens and chunk.start_line != chunk.end_line:
                oversized.append({**where, "tokens": chunk.token_count})
            covered.update(range(chunk.start_line, chunk.end_line + 1))
        gap = next((n for n, line in enumerate(lines, start=1) if line.strip() and n not in covered), None)
        if gap is not None:
            uncovered.append({"path": source.path, "line": gap})
    timings["chunk"] = round(time.perf_counter() - started, 2)

    started = time.perf_counter()
    edges = build_graph(parsed, go_module_paths((f.path, f.text) for f in digest.files))
    timings["graph"] = round(time.perf_counter() - started, 2)

    ordered = sorted(tokens)
    stats = {
        "parsed_files": sum(p.supported for p in parsed.values()),
        "files_with_syntax_errors": sorted(path for path, p in parsed.items() if p.has_errors)[:20],
        "symbols_by_kind": dict(Counter(str(s.kind) for p in parsed.values() for s in p.symbols).most_common()),
        "routes": sum(len(p.routes) for p in parsed.values()),
        "file_tags": dict(Counter(tag for p in parsed.values() for tag in p.tags)),
        "chunks": len(tokens),
        "chunk_types": dict(chunk_types.most_common()),
        "chunk_tokens": {"p50": ordered[len(ordered) // 2], "p90": ordered[int(len(ordered) * 0.9)],
                         "max": ordered[-1]} if ordered else {},
        "graph": graph_stats(edges),
        "timings_s": timings,
    }
    checks = [
        {"name": "chunk text equals its source lines", "passed": not mismatched, "mismatches": mismatched[:20]},
        {"name": "every non-blank line is in a chunk", "passed": not uncovered, "uncovered": uncovered[:20]},
        {"name": f"chunks fit {settings.max_tokens} tokens unless they are a single line", "passed": not oversized,
         "oversized": oversized[:20]},
    ]
    return stats, checks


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
    structure = report["structure"]
    print(f"\n  parsing: {structure['parsed_files']} files with a grammar, "
          f"{len(structure['files_with_syntax_errors'])} with syntax errors, {structure['routes']} HTTP routes")
    print(f"    symbols: {structure['symbols_by_kind']}")
    print(f"    file tags: {structure['file_tags']}")
    print(f"  chunks: {structure['chunks']} {structure['chunk_types']}")
    print(f"    tokens: {structure['chunk_tokens']}")
    print(f"  code graph (edges by resolution): {structure['graph']}")
    print(f"  timings (s): {structure['timings_s']}")
    print("\n  audit:")
    for check in report["audit"]["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(f"    [{status}] {check['name']}")
        if not check["passed"]:
            details = {k: v for k, v in check.items() if k not in {"name", "passed"} and v}
            print(f"           {json.dumps(details)[:800]}")


async def _index(args: argparse.Namespace) -> int:
    from app.workers.dispatch import CeleryDispatcher
    from app.workers.ingestion_worker import run_job

    settings = get_settings()
    target = await resolve_target(args.url, settings, branch=args.branch, subdirectory=args.subdir)
    engine = create_engine(settings.database)
    sessions = create_session_factory(engine)
    try:
        async with sessions() as session, session.begin():
            repository, created = await register_repository(session, target)
            job, job_created = await request_indexing(
                session, repository, full=args.full, heartbeat_timeout_s=settings.worker.heartbeat_timeout_s
            )
            repository_id, job_id, kind = repository.id, job.id, job.kind
        where = f"{target.metadata.full_name} @ {target.ref}"
        if target.subdirectory:
            where += f" /{target.subdirectory}"
        print(f"{where}: repository {repository_id} ({'registered' if created else 'already registered'})")
        print(f"job {job_id}: {kind} ({'queued' if job_created else 'already queued'})")
        if args.inline:
            await run_job(job_id, settings)
        else:
            await asyncio.to_thread(CeleryDispatcher().dispatch, job_id)
            print("sent to the worker")
            if not args.wait:
                return 0
            await _follow(sessions, job_id)
        return await _print_job(sessions, job_id)
    finally:
        await engine.dispose()


async def _follow(sessions: async_sessionmaker[AsyncSession], job_id: Any) -> None:
    last, started, hinted = "", time.monotonic(), False
    while True:
        async with sessions() as session:
            job = await crud.get_job(session, job_id)
        line = f"  {job.status:<9} {job.stage:<9} {json.dumps(job.progress)}"
        if line != last:
            print(line, flush=True)
            last = line
        if job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED):
            return
        if job.status == JobStatus.QUEUED and not hinted and time.monotonic() - started > 30:
            hinted = True
            print("  still queued after 30 s: is the worker running? (see README, 'Run the worker')", flush=True)
        await asyncio.sleep(2)


async def _print_job(sessions: async_sessionmaker[AsyncSession], job_id: Any) -> int:
    async with sessions() as session:
        job = await crud.get_job(session, job_id)
        repository = await crud.get_repository(session, job.repository_id)
    print(f"\njob {job.id}: {job.status} ({job.kind})")
    if job.error:
        print(f"  error [{job.error_code}]: {job.error}")
    print(f"  files: {job.diff}")
    stats = {k: v for k, v in (job.stats or {}).items() if k != "chunk_types"}
    print(f"  stats: {stats}")
    if job.stats.get("chunk_types"):
        print(f"  chunk types indexed: {job.stats['chunk_types']}")
    print(f"  timings (s): {job.timings}")
    print(f"repository {repository.owner}/{repository.name} @ {repository.branch}: {repository.status}, "
          f"commit {(repository.commit_sha or '-')[:12]}, {repository.file_count} files, "
          f"{repository.chunk_count} chunks in {repository.collection_name}")
    return 0 if job.status == JobStatus.SUCCEEDED else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="RepoMind admin commands")
    sub = parser.add_subparsers(dest="command", required=True)
    preview = sub.add_parser("preview", help="Check out a repository and audit its GitIngest digest")
    preview.add_argument("url")
    preview.add_argument("--branch", help="Branch, tag or commit SHA (overrides the URL's ref)")
    preview.add_argument("--subdir", help="Only ingest this subdirectory (overrides the URL's)")
    preview.add_argument("--report", type=Path, help="Write the full report as JSON")
    index = sub.add_parser("index", help="Register a repository and index it (incrementally after the first run)")
    index.add_argument("url")
    index.add_argument("--branch", help="Branch, tag or commit SHA (overrides the URL's ref)")
    index.add_argument("--subdir", help="Only index this subdirectory (overrides the URL's)")
    index.add_argument("--full", action="store_true", help="Re-chunk and re-embed every file")
    mode = index.add_mutually_exclusive_group()
    mode.add_argument("--inline", action="store_true", help="Run the job in this process instead of the worker")
    mode.add_argument("--wait", action="store_true", help="Send the job to the worker and follow it to the end")
    args = parser.parse_args(argv)

    # Repository text (emoji in commit messages, non-Latin READMEs) must not crash a
    # cp1252 Windows console or pipe.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    settings = get_settings()
    configure_logging(settings.app.log_level, json=settings.app.log_json)
    try:
        if args.command == "index":
            return asyncio.run(_index(args))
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
