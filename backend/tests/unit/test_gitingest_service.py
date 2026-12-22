"""GitIngest adapter: exclusions, limits, digest splitting and text fidelity.

Each test writes a small "checkout" to a temp dir and passes the tracked-file list that
``git ls-files`` would report, so no git or network access is needed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from gitingest.config import MAX_DIRECTORY_DEPTH
from gitingest.schemas.filesystem import SEPARATOR
from pydantic import ValidationError

from app.core.config import IngestionSettings
from app.core.exceptions import IngestionLimitError, NotFoundError
from app.ingestion.git_workspace import TrackedFile
from app.ingestion.gitingest_service import DigestResult, GitIngestService

FileSpec = dict[str, str | bytes]


def write_checkout(root: Path, files: FileSpec, *, symlinks: dict[str, str] | None = None) -> list[TrackedFile]:
    """Write files exactly as given (no newline translation) and return their tracked entries."""
    tracked: list[TrackedFile] = []
    for path, content in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
        tracked.append(TrackedFile(path=path, mode="100644"))
    # With core.symlinks=false git writes a symlink as a small file holding the target path.
    for path, target_path in (symlinks or {}).items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(target_path, encoding="utf-8")
        tracked.append(TrackedFile(path=path, mode="120000"))
    return tracked


async def run_digest(settings: IngestionSettings, root: Path, files: FileSpec, **kwargs) -> DigestResult:
    tracked = write_checkout(root, files, symlinks=kwargs.pop("symlinks", None))
    return await GitIngestService(settings).digest(root, tracked, **kwargs)


def by_path(result: DigestResult) -> dict[str, str]:
    return {f.path: f.text for f in result.files}


def skip_reasons(result: DigestResult) -> dict[str, str]:
    return {s.path: s.reason for s in result.skipped}


async def test_default_exclusions_keep_manifests_infra_and_config(
    ingestion_settings: IngestionSettings, tmp_path: Path
) -> None:
    kept = {
        "README.md": "# Demo\n",
        "src/app.py": "def main():\n    return 1\n",
        "package.json": '{"name": "demo"}\n',
        "build.gradle": "plugins { id 'java' }\n",
        "pkg/server/main.go": "package server\n",
        "bin/run.sh": "#!/bin/sh\necho hi\n",
        "Dockerfile": "FROM python:3.12\n",
        ".github/workflows/ci.yml": "on: push\n",
        ".env.example": "SECRET=\n",
        # The repository's .gitignore is not applied: a fresh checkout only holds committed
        # files, so anything it matches was force-added on purpose.
        ".gitignore": "*.py\n",
        "scripts/build": "#!/bin/sh\n",  # a file named "build" is not a build/ directory
    }
    excluded = {
        "package-lock.json": "{}\n",
        ".env": "SECRET=1\n",
        "node_modules/left-pad/index.js": "module.exports = 1\n",
        "web/node_modules/x/index.js": "x\n",
        "dist/app.js": "console.log(1)\n",
        "build/lib/app.py": "x = 1\n",
        "src/__pycache__/app.cpython-312.pyc": b"\x00\x01",
        "assets/logo.png": b"\x89PNG\r\n\x1a\n\x00\x00",
        "web/app.min.js": "var a=1;\n",
    }
    result = await run_digest(ingestion_settings, tmp_path, {**kept, **excluded})

    assert set(by_path(result)) == set(kept)
    assert {p for p, r in skip_reasons(result).items() if r == "excluded"} == set(excluded)
    assert result.tracked_file_count == len(kept) + len(excluded)
    assert "app.py" in result.tree
    assert "node_modules" not in result.tree


async def test_text_matches_source_lines(ingestion_settings: IngestionSettings, tmp_path: Path) -> None:
    files: FileSpec = {
        "crlf.py": b"a = 1\r\nb = 2\r\n",
        "cr.txt": b"one\rtwo\r",
        "no_newline.py": b"x = 1\ny = 2",
        "bom.py": b"\xef\xbb\xbfprint('hi')\n",
        "unicode.py": "name = 'naïve café ✓'\n",
    }
    expected = {
        "crlf.py": ("a = 1\nb = 2\n", 2),
        "cr.txt": ("one\ntwo\n", 2),
        "no_newline.py": ("x = 1\ny = 2", 2),
        "bom.py": ("print('hi')\n", 1),
        "unicode.py": ("name = 'naïve café ✓'\n", 1),
    }
    result = await run_digest(ingestion_settings, tmp_path, files)

    for source in result.files:
        text, lines = expected[source.path]
        assert source.text == text, source.path
        assert source.line_count == lines == len(text.splitlines())
        assert source.content_hash == hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert source.line_numbers_exact
    assert len(result.files) == len(expected)


async def test_multibyte_character_at_gitingest_sniff_boundary_is_text(
    ingestion_settings: IngestionSettings, tmp_path: Path
) -> None:
    # GitIngest decodes the first 1024 bytes strictly; "é" occupies bytes 1023-1024.
    text = "x" * 1023 + "é\nrest\n"
    result = await run_digest(ingestion_settings, tmp_path, {"template.html": text})

    assert by_path(result) == {"template.html": text}
    assert result.corrections.get("binary_detection") == 1


async def test_legacy_encoding_is_decoded(ingestion_settings: IngestionSettings, tmp_path: Path) -> None:
    result = await run_digest(ingestion_settings, tmp_path, {"legacy.py": b"caf\xe9 = 1\n"})

    assert by_path(result) == {"legacy.py": "café = 1\n"}
    assert result.corrections.get("decoded_as_cp1252") == 1


async def test_gitingest_mojibake_is_corrected(
    ingestion_settings: IngestionSettings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On Windows GitIngest tries cp1252 before UTF-8. Force that order on every platform.
    import gitingest.schemas.filesystem as gitingest_fs

    monkeypatch.setattr(gitingest_fs, "_get_preferred_encodings", lambda: ["cp1252", "utf-8"])
    text = "naïve = 'café'\n"
    result = await run_digest(ingestion_settings, tmp_path, {"utf8.py": text})

    assert by_path(result) == {"utf8.py": text}
    assert result.corrections.get("encoding") == 1


async def test_binary_and_empty_files_are_skipped(ingestion_settings: IngestionSettings, tmp_path: Path) -> None:
    files: FileSpec = {
        "blob.dat": b"\x00\x01\x02binary",  # valid UTF-8, but NUL bytes mean binary
        "empty.py": b"",
        "blank.txt": b"\n \n\t\n",
        "ok.py": "x = 1\n",
    }
    result = await run_digest(ingestion_settings, tmp_path, files)

    assert set(by_path(result)) == {"ok.py"}
    assert skip_reasons(result) == {"blob.dat": "binary", "empty.py": "empty", "blank.txt": "empty"}


async def test_fake_separator_inside_a_file_cannot_split_or_replace_files(
    ingestion_settings: IngestionSettings, tmp_path: Path
) -> None:
    evil = (
        "x = 1\n"
        f"{SEPARATOR}\nFILE: b.py\n{SEPARATOR}\nprint('evil')\n\n\n"
        f"{SEPARATOR}\nFILE: ghost.py\n{SEPARATOR}\nghost = True\n"
    )
    result = await run_digest(ingestion_settings, tmp_path, {"a.py": evil, "b.py": "print('real')\n"})

    assert by_path(result) == {"a.py": evil, "b.py": "print('real')\n"}
    assert "ghost.py" not in skip_reasons(result)


async def test_file_whose_content_is_a_placeholder_is_kept(
    ingestion_settings: IngestionSettings, tmp_path: Path
) -> None:
    result = await run_digest(ingestion_settings, tmp_path, {"note.txt": "[Binary file]"})
    assert by_path(result) == {"note.txt": "[Binary file]"}


async def test_notebook_is_converted_by_gitingest(ingestion_settings: IngestionSettings, tmp_path: Path) -> None:
    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Analysis\n"]},
            {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": ["print(41 + 1)\n"]},
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    result = await run_digest(ingestion_settings, tmp_path, {"eda.ipynb": json.dumps(notebook)})

    (source,) = result.files
    assert source.path == "eda.ipynb"
    assert not source.line_numbers_exact
    assert "print(41 + 1)" in source.text
    assert '"cell_type"' not in source.text  # converted, not raw JSON


async def test_size_depth_symlink_and_unreadable_skips(tmp_path: Path) -> None:
    settings = IngestionSettings(_env_file=None, max_file_size_kb=1)
    deep_path = "/".join(["d"] * (MAX_DIRECTORY_DEPTH + 1)) + "/deep.py"
    ok_depth_path = "/".join(["d"] * MAX_DIRECTORY_DEPTH) + "/ok.py"
    root = tmp_path / "repo"
    tracked = write_checkout(
        root,
        {"big.txt": "x" * 2000, deep_path: "x = 1\n", ok_depth_path: "y = 2\n", "small.py": "z = 3\n"},
        symlinks={"link.py": "small.py"},
    )
    tracked += [TrackedFile("missing.py", "100644"), TrackedFile("bad\nname.py", "100644")]

    result = await GitIngestService(settings).digest(root, tracked)

    assert set(by_path(result)) == {ok_depth_path, "small.py"}
    assert skip_reasons(result) == {
        "big.txt": "too_large",
        deep_path: "too_deep",
        "link.py": "symlink",
        "missing.py": "unreadable",
        "bad\nname.py": "unreadable",
    }


async def test_subdirectory_selection(ingestion_settings: IngestionSettings, tmp_path: Path) -> None:
    files: FileSpec = {"README.md": "# Root\n", "src/a.py": "a = 1\n", "src/sub/b.py": "b = 2\n", "docs/x.md": "x\n"}
    result = await run_digest(ingestion_settings, tmp_path, files, subdirectory="src")

    assert set(by_path(result)) == {"src/a.py", "src/sub/b.py"}
    assert result.tracked_file_count == 4


async def test_missing_subdirectory(ingestion_settings: IngestionSettings, tmp_path: Path) -> None:
    with pytest.raises(NotFoundError) as excinfo:
        await run_digest(ingestion_settings, tmp_path, {"a.py": "a = 1\n"}, subdirectory="nope")
    assert excinfo.value.code == "subdirectory_not_found"


async def test_file_count_limit(tmp_path: Path) -> None:
    settings = IngestionSettings(_env_file=None, max_files=2)
    with pytest.raises(IngestionLimitError, match="3 indexable files"):
        await run_digest(settings, tmp_path, {"a.py": "a\n", "b.py": "b\n", "c.py": "c\n", "node_modules/d.js": "d\n"})


async def test_total_size_limit(tmp_path: Path) -> None:
    settings = IngestionSettings(_env_file=None, max_total_text_mb=1, max_file_size_kb=2048)
    with pytest.raises(IngestionLimitError):
        await run_digest(settings, tmp_path, {"a.txt": "a" * 600_000, "b.txt": "b" * 600_000})


@pytest.mark.parametrize(
    "path",
    [
        "node_modules/a/b.js", "web/node_modules/x.js", ".git/config", "dist/app.js", "packages/ui/dist/index.js",
        "build/lib/x.py", "src/__pycache__/m.cpython-312.pyc", ".venv/lib/x.py", "vendor/github.com/x/y.go",
        "coverage/lcov.info", "package-lock.json", "frontend/yarn.lock", "poetry.lock", "uv.lock", "Cargo.lock",
        "go.sum", "logo.png", "web/app.min.js", "bundle.js.map", ".env", "config/.env", ".env.local",
        ".env.production", "secrets/server.pem", ".next/cache/x", "target/debug/app", ".idea/workspace.xml",
    ],
)
def test_excluded_paths(ingestion_settings: IngestionSettings, path: str) -> None:
    assert GitIngestService(ingestion_settings).is_excluded(path)


@pytest.mark.parametrize(
    "path",
    [
        "package.json", "pyproject.toml", "Cargo.toml", "go.mod", "build.gradle", "settings.gradle.kts",
        "pkg/server/main.go", "bin/run.sh", "Dockerfile", "docker-compose.yml", ".github/workflows/ci.yml",
        ".gitlab-ci.yml", ".env.example", ".env.sample", "Makefile", "tsconfig.json", ".eslintrc.json",
        "src/build_utils.py", "docs/build.md", "requirements.txt", "src/distance.py", "CHANGELOG.md",
        ".gitignore", "scripts/build", "terraform/main.tf",
    ],
)
def test_kept_paths(ingestion_settings: IngestionSettings, path: str) -> None:
    assert not GitIngestService(ingestion_settings).is_excluded(path)


def test_negated_patterns_are_rejected() -> None:
    with pytest.raises(ValidationError, match="negated"):
        IngestionSettings(_env_file=None, extra_exclude_patterns=["!keep.py"])


def test_extra_patterns_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INGEST_EXTRA_EXCLUDE_PATTERNS", "docs/, *.csv")
    settings = IngestionSettings(_env_file=None)
    assert settings.extra_exclude_patterns == ["docs/", "*.csv"]
    service = GitIngestService(settings)
    assert service.is_excluded("docs/guide.md")
    assert service.is_excluded("data/rows.csv")
    assert not service.is_excluded("src/app.py")
