"""GitIngest integration: turn a checkout into per-file text documents.

GitIngest (pinned to 0.3.1) produces the repository digest: it walks the checkout,
decides which files are text, converts notebooks, and renders the directory tree and
summary. This module wraps it to make the result safe and exact:

1. **Pre-scan** the commit's tracked files (``git ls-files``) to enforce our limits and
   record why each file is skipped. GitIngest itself stops silently at 10k files.
2. **Run GitIngest with our exclusion patterns** instead of its built-in defaults, which
   drop build manifests (``*.gradle``) and common source directories (``pkg/``, ``bin/``).
   GitIngest keeps patterns in an unordered set, so ours contain no ``!`` negations.
3. **Split the digest** back into files. A ``FILE:`` header is accepted only for a path
   that is really in the commit. The digest decides *which* files are included and gives
   GitIngest's verdict on each (text, binary, empty, unreadable).
4. **Take each file's text from its bytes and cross-check it against GitIngest's.**
   GitIngest 0.3.1 tries the platform's preferred encoding first (cp1252 on Windows), which
   turns UTF-8 text into mojibake, and judges binary-ness from a strict decode of the first
   1 KB, which marks a text file as binary when a multibyte character straddles that
   boundary. Disagreements are counted in ``DigestResult.corrections``. Because text never
   comes from slicing the digest, a fake separator inside one file can't alter another.
   Notebooks are converted by GitIngest's own reader.

Text is newline-normalized exactly like Python's universal newlines (what GitIngest
uses), so line N here is line N on GitHub.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

import gitingest.ingestion as _gitingest_ingestion
from gitingest.config import MAX_DIRECTORY_DEPTH
from gitingest.ingestion import ingest_query
from gitingest.query_parser import parse_local_dir_path
from gitingest.schemas import FileSystemNode, FileSystemNodeType
from gitingest.schemas.filesystem import SEPARATOR
from pathspec import PathSpec
from pathspec.patterns.gitignore.spec import GitIgnoreSpecPattern

from app.core.config import IngestionSettings
from app.core.exceptions import IngestionLimitError, NotFoundError
from app.core.logging import get_logger
from app.ingestion.git_workspace import TrackedFile

logger = get_logger(__name__)


def _compile(patterns: Iterable[str]) -> PathSpec:
    # GitIngest's own matcher uses "gitwildmatch", a deprecated alias of this class in pathspec 1.x.
    return PathSpec.from_lines(GitIgnoreSpecPattern, patterns)


@functools.lru_cache(maxsize=16)
def _compiled_spec(patterns: frozenset[str]) -> PathSpec:
    return _compile(patterns)


def _should_exclude_cached(path: Path, base_path: Path, ignore_patterns: set[str]) -> bool:
    """Same matching as GitIngest 0.3.1's ``_should_exclude``, with the PathSpec compiled once.

    The original compiles every pattern for every path it visits (~6 ms per path with our
    ~150 patterns, i.e. ~30 s for a 5,000-file repository). Pattern order is irrelevant
    because our patterns contain no negations.
    """
    try:
        relative = path.relative_to(base_path)
    except ValueError:
        return True  # outside the repository: excluded, as in GitIngest
    return _compiled_spec(frozenset(ignore_patterns)).match_file(str(relative))


_gitingest_ingestion._should_exclude = _should_exclude_cached

SkipReason = Literal["excluded", "symlink", "too_large", "too_deep", "binary", "empty", "unreadable", "not_in_digest"]

_HEADER_RE = re.compile(rf"^{SEPARATOR}\n(FILE|SYMLINK): ([^\n]+)\n{SEPARATOR}\n", re.MULTILINE)
_PLACEHOLDERS: dict[str, SkipReason] = {
    "[Binary file]": "binary",
    "[Empty file]": "empty",
    "Error reading file": "unreadable",
    "Error: Unable to decode file with available encodings": "unreadable",
}
_BINARY_SNIFF_BYTES = 8192


@dataclass(frozen=True, slots=True)
class SourceFile:
    path: str  # repository-relative POSIX path
    text: str  # decoded, newline-normalized
    size_bytes: int
    line_count: int
    content_hash: str  # sha256 of the normalized text (stable across platforms)
    # False for notebooks: GitIngest converts them, so line numbers refer to the converted text.
    line_numbers_exact: bool = True


@dataclass(frozen=True, slots=True)
class SkippedFile:
    path: str
    reason: SkipReason
    detail: str | None = None


@dataclass(slots=True)
class DigestResult:
    summary: str
    tree: str
    files: list[SourceFile]
    skipped: list[SkippedFile]
    tracked_file_count: int
    corrections: dict[str, int] = field(default_factory=dict)

    def skipped_by_reason(self) -> dict[str, int]:
        return dict(Counter(item.reason for item in self.skipped))

    @property
    def total_lines(self) -> int:
        return sum(f.line_count for f in self.files)


def count_lines(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


class GitIngestService:
    def __init__(self, settings: IngestionSettings) -> None:
        self._settings = settings
        self._exclude_spec = _compile(settings.all_exclude_patterns)

    async def digest(
        self,
        root: Path,
        tracked_files: list[TrackedFile],
        *,
        subdirectory: str = "",
        owner: str | None = None,
        repo: str | None = None,
        ref: str | None = None,
        commit_sha: str | None = None,
    ) -> DigestResult:
        return await asyncio.to_thread(
            self._digest_sync, root, tracked_files, subdirectory, owner, repo, ref, commit_sha
        )

    def _digest_sync(
        self,
        root: Path,
        tracked_files: list[TrackedFile],
        subdirectory: str,
        owner: str | None,
        repo: str | None,
        ref: str | None,
        commit_sha: str | None,
    ) -> DigestResult:
        if subdirectory and not (root / subdirectory).is_dir():
            raise NotFoundError(
                f"Subdirectory '{subdirectory}' does not exist at this commit.", code="subdirectory_not_found"
            )
        max_file_size = self._settings.max_file_size_kb * 1024
        candidates, skipped = self._prescan(root, tracked_files, subdirectory, max_file_size)

        if len(candidates) > self._settings.max_files:
            raise IngestionLimitError(
                f"Repository has {len(candidates)} indexable files, above the limit of "
                f"{self._settings.max_files}. Select a subdirectory to index part of it.",
                details={"files": len(candidates), "limit": self._settings.max_files},
            )
        total_bytes = sum(candidates.values())
        if total_bytes > self._settings.max_total_text_mb * 1024 * 1024:
            raise IngestionLimitError(
                f"Indexable files total {total_bytes / 1024 / 1024:.0f} MB, above the "
                f"{self._settings.max_total_text_mb} MB limit. Select a subdirectory.",
                details={"size_mb": round(total_bytes / 1024 / 1024, 1)},
            )

        # Symlinks are checked out as plain files (core.symlinks=false); exclude them exactly.
        symlink_patterns = {
            "/" + GitIgnoreSpecPattern.escape(item.path) for item in skipped if item.reason == "symlink"
        }
        query = parse_local_dir_path(str(root))
        query.ignore_patterns = set(self._settings.all_exclude_patterns) | symlink_patterns
        query.include_patterns = None
        query.max_file_size = max_file_size
        query.subpath = f"/{subdirectory}" if subdirectory else "/"
        query.user_name, query.repo_name = owner, repo
        query.branch, query.commit = ref, commit_sha
        summary, tree, content = ingest_query(query)

        segments = _split_digest(content, set(candidates))
        files: list[SourceFile] = []
        corrections: Counter[str] = Counter()
        for path, digest_text in segments.items():
            result = _build_source_file(root, path, candidates[path], digest_text, corrections)
            if isinstance(result, SkippedFile):
                skipped.append(result)
            else:
                files.append(result)
        for path in candidates.keys() - segments.keys():
            skipped.append(SkippedFile(path, "not_in_digest", "GitIngest did not include this file"))

        if corrections:
            logger.info("gitingest_corrections", **corrections)
        return DigestResult(
            summary=summary,
            tree=tree,
            files=files,
            skipped=sorted(skipped, key=lambda s: s.path),
            tracked_file_count=len(tracked_files),
            corrections=dict(corrections),
        )

    def _prescan(
        self, root: Path, tracked_files: list[TrackedFile], subdirectory: str, max_file_size: int
    ) -> tuple[dict[str, int], list[SkippedFile]]:
        prefix = f"{subdirectory}/" if subdirectory else ""
        candidates: dict[str, int] = {}
        skipped: list[SkippedFile] = []
        for tracked in tracked_files:
            path = tracked.path
            if prefix and not path.startswith(prefix):
                continue  # outside the selected subdirectory
            if "\n" in path or "\r" in path:
                skipped.append(SkippedFile(path, "unreadable", "newline in file name"))
            elif tracked.is_symlink:
                skipped.append(SkippedFile(path, "symlink"))
            elif self._exclude_spec.match_file(path):
                skipped.append(SkippedFile(path, "excluded"))
            elif path[len(prefix):].count("/") > MAX_DIRECTORY_DEPTH:
                skipped.append(SkippedFile(path, "too_deep", f"more than {MAX_DIRECTORY_DEPTH} directories deep"))
            else:
                try:
                    size = (root / path).stat().st_size
                except OSError as exc:
                    skipped.append(SkippedFile(path, "unreadable", exc.__class__.__name__))
                    continue
                if size > max_file_size:
                    skipped.append(SkippedFile(path, "too_large", f"{size} bytes"))
                else:
                    candidates[path] = size
        return candidates, skipped

    def is_excluded(self, path: str) -> bool:
        return self._exclude_spec.match_file(path)


def _split_digest(content: str, valid_paths: set[str]) -> dict[str, str | None]:
    """Map each file path in a GitIngest digest to its text (in digest order).

    GitIngest renders a file as ``SEP\\nFILE: path\\nSEP\\n<text>\\n\\n`` and joins files with
    ``\\n``. A value of ``None`` means the segment didn't have the expected shape, so the
    caller falls back to reading the file through GitIngest's own reader.
    """
    headers: list[tuple[str, int, int]] = []
    seen: set[str] = set()
    for match in _HEADER_RE.finditer(content):
        kind, path = match.group(1), match.group(2)
        if kind == "FILE" and path in valid_paths and path not in seen:
            seen.add(path)
            headers.append((path, match.start(), match.end()))

    segments: dict[str, str | None] = {}
    for index, (path, _start, end) in enumerate(headers):
        is_last = index == len(headers) - 1
        stop = len(content) if is_last else headers[index + 1][1]
        segment = content[end:stop]
        suffix = "\n\n" if is_last else "\n\n\n"
        segments[path] = segment[: -len(suffix)] if segment.endswith(suffix) else None
    return segments


def _build_source_file(
    root: Path, path: str, size: int, digest_text: str | None, corrections: Counter[str]
) -> SourceFile | SkippedFile:
    absolute = root / path
    try:
        raw = absolute.read_bytes()
    except OSError as exc:
        return SkippedFile(path, "unreadable", exc.__class__.__name__)
    if not raw.strip():
        return SkippedFile(path, "empty")

    placeholder = _placeholder_reason(digest_text, raw)
    is_notebook = PurePosixPath(path).suffix.lower() == ".ipynb"

    if is_notebook:
        if placeholder is not None:
            return SkippedFile(path, placeholder, "GitIngest could not convert the notebook")
        # Convert through GitIngest's own reader rather than trusting the digest slice,
        # which a crafted header in an earlier file could have displaced.
        text = normalize_newlines(_gitingest_read(absolute, path))
        exact = False
    else:
        if _looks_binary(raw):
            return SkippedFile(path, "binary")
        decoded = _decode_text(raw)
        if decoded is None:
            return SkippedFile(path, "unreadable", "could not decode")
        text, encoding = decoded
        if placeholder == "binary":
            corrections["binary_detection"] += 1
        elif placeholder is not None:
            corrections["unreadable_recovered"] += 1
        elif digest_text is not None and digest_text.removeprefix("\ufeff") != text:
            corrections["encoding"] += 1
        if encoding != "utf-8":
            corrections[f"decoded_as_{encoding}"] += 1
        exact = True

    if not text.strip():
        return SkippedFile(path, "empty")
    return SourceFile(
        path=path,
        text=text,
        size_bytes=size,
        line_count=count_lines(text),
        content_hash=content_hash(text),
        line_numbers_exact=exact,
    )


def _placeholder_reason(digest_text: str | None, raw: bytes) -> SkipReason | None:
    if digest_text is None:
        return None
    reason = _PLACEHOLDERS.get(digest_text)
    if reason is None and digest_text.startswith(("Error reading file with ", "Error processing notebook: ")):
        reason = "unreadable"
    if reason is None:
        return None
    # A file whose real content is exactly the placeholder text is not a placeholder.
    if raw.decode("utf-8", errors="ignore").strip() == digest_text:
        return None
    return reason


def _looks_binary(raw: bytes) -> bool:
    sample = raw[:_BINARY_SNIFF_BYTES]
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError as exc:
        # A multibyte character cut off at the end of the sample is still text.
        if exc.start >= len(sample) - 3:
            return False
    control = sum(1 for byte in sample if byte < 32 and byte not in (9, 10, 12, 13, 8))
    return control / max(1, len(sample)) > 0.1


def _decode_text(raw: bytes) -> tuple[str, str] | None:
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        return normalize_newlines(text.removeprefix("\ufeff")), encoding
    return None


def _gitingest_read(absolute: Path, path: str) -> str:
    node = FileSystemNode(name=absolute.name, type=FileSystemNodeType.FILE, path_str=path, path=absolute)
    return node.content
