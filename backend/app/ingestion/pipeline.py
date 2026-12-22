"""Indexing pipeline: one ingestion job, from checkout to a committed index.

Stages, recorded on the job as it runs:

1. ``checkout``: fresh GitHub metadata and a shallow checkout of the repository's ref.
2. ``digest``: GitIngest turns the checkout into per-file text (``gitingest_service.py``).
3. ``analyze``: every file is parsed, the code graph is rebuilt, and files are compared by
   content hash with the files indexed last time: added, modified, deleted, unchanged.
4. ``embed``: added and modified files are chunked, and their chunks embedded (through the
   embedding cache) and upserted to Qdrant in batches.
5. ``prune``: points of those files and of deleted files that the new chunks didn't
   replace are deleted.
6. ``finalize``: one transaction writes the file table, symbols, edges, repository state and
   job result, after checking that the job's lease is still ours.

Unchanged files are not chunked, embedded or written. Inserts come before deletes: a run
that fails midway leaves the previous chunks searchable, and the next run repairs the index,
because PostgreSQL (committed last) still holds the old content hashes. A sync becomes a
full reindex when one is requested, when the embedding model (and so the collection) or
``INDEX_VERSION`` changed, or when Qdrant's point count for the repository disagrees with
PostgreSQL's.

A background heartbeat keeps the job's lease alive during long stages. If another worker
takes the job over (the heartbeat stalled past the timeout), this run stops at its next
progress update and never commits.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any

from sqlalchemy import delete, insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppError
from app.core.logging import bind_request_context, get_logger
from app.database import crud
from app.database.models import (
    CodeEdge,
    CodeSymbol,
    IndexedFile,
    IngestionJob,
    JobKind,
    JobStatus,
    Repository,
    RepositoryStatus,
)
from app.embeddings.embedding_service import EmbeddingIdentity, EmbeddingService
from app.ingestion.chunker import Chunker, ChunkType
from app.ingestion.gitingest_service import DigestResult, GitIngestService, SourceFile
from app.ingestion.graph import Edge, build_graph, go_module_paths, graph_stats
from app.ingestion.languages import FileCategory, classify_file, detect_language, file_extension
from app.ingestion.metadata import ChunkMetadata, RepositoryContext, build_chunk_metadata
from app.ingestion.parser import ParsedFile, parse_source
from app.ingestion.registration import github_metadata
from app.ingestion.source import RepositorySource, Snapshot
from app.vectorstore.qdrant_store import IndexPoint, QdrantStore
from app.vectorstore.sparse import SparseVector, encode_document, tokenize

logger = get_logger(__name__)

# Bump when parsing, chunking or the payload change so that existing chunks must be rebuilt:
# each repository's next sync is then a full reindex.
INDEX_VERSION = 1
_EMBED_BATCH = 128
_INSERT_BATCH = 2000
_README_EXCERPT_CHARS = 4000
_README_SUFFIXES = (".md", ".markdown", ".rst", ".txt", "")


class LeaseLostError(Exception):
    """Another worker took the job over; this run must not write anything more."""


@dataclass(frozen=True, slots=True)
class FileDiff:
    added: list[str]
    modified: list[str]
    deleted: list[str]
    unchanged: list[str]

    def counts(self) -> dict[str, int]:
        return {"added": len(self.added), "modified": len(self.modified), "deleted": len(self.deleted),
                "unchanged": len(self.unchanged)}


def diff_files(current: dict[str, str], previous: dict[str, str]) -> FileDiff:
    """Compare two ``path -> content hash`` maps."""
    common = current.keys() & previous.keys()
    return FileDiff(
        added=sorted(current.keys() - previous.keys()),
        modified=sorted(path for path in common if current[path] != previous[path]),
        deleted=sorted(previous.keys() - current.keys()),
        unchanged=sorted(path for path in common if current[path] == previous[path]),
    )


def dense_text(metadata: ChunkMetadata, text: str) -> str:
    """What gets embedded: a short header that places the chunk, then its text."""
    lines = [f"{metadata.file_path} ({metadata.programming_language})"]
    if metadata.symbol_name:
        lines.append(f"{metadata.symbol_kind or metadata.chunk_type} {metadata.symbol_name}")
    elif metadata.heading_path:
        lines.append(" > ".join(metadata.heading_path))
    if metadata.chunk_type == ChunkType.FUNCTION_PART and metadata.signature:
        lines.append(metadata.signature)  # the window may not include the declaration
    return "\n".join(lines) + "\n\n" + text


def sparse_terms(metadata: ChunkMetadata) -> list[str]:
    """Extra BM25 terms: the file path, the symbol name and the section headings."""
    return [term for part in (metadata.file_path, metadata.symbol_name or "", *metadata.heading_path)
            for term in tokenize(part)]


@dataclass(frozen=True, slots=True)
class _FileFacts:
    language: str
    category: FileCategory
    parsed: ParsedFile


@dataclass(frozen=True, slots=True)
class _PreparedChunk:
    metadata: ChunkMetadata
    text: str
    dense: str
    sparse: SparseVector


@dataclass(slots=True)
class _Indexed:
    point_ids: set[str] = field(default_factory=set)
    chunk_counts: Counter[str] = field(default_factory=Counter)
    chunk_types: Counter[str] = field(default_factory=Counter)
    cache_hits: int = 0
    truncated: int = 0


@dataclass(slots=True)
class _Run:
    job_id: uuid.UUID
    token: uuid.UUID
    repository_id: uuid.UUID
    kind: JobKind
    stage: str = "starting"
    started: float = field(default_factory=time.perf_counter)
    timings: dict[str, float] = field(default_factory=dict)
    progress: dict[str, int] = field(default_factory=dict)
    lease_lost: bool = False

    def timed(self, stage: str, since: float) -> None:
        self.timings[stage] = round(time.perf_counter() - since, 2)


class IndexingPipeline:
    def __init__(
        self,
        settings: Settings,
        sessions: async_sessionmaker[AsyncSession],
        embedder: EmbeddingService,
        store: QdrantStore,
        source: RepositorySource,
    ) -> None:
        self._settings = settings
        self._sessions = sessions
        self._embedder = embedder
        self._store = store
        self._source = source

    async def run(self, job_id: uuid.UUID) -> JobStatus | None:
        """Run one job. Returns its final status, or None when this run did not own the job
        (already finished, running elsewhere, or taken over midway)."""
        async with self._sessions() as session, session.begin():
            token = await crud.claim_job(session, job_id, heartbeat_timeout_s=self._settings.worker.heartbeat_timeout_s)
            if token is None:
                logger.info("job_not_claimable", job_id=str(job_id))
                return None
            job = await crud.get_job(session, job_id)
            repository = await crud.get_repository(session, job.repository_id)
            repository.status = RepositoryStatus.INDEXING
            run = _Run(job_id=job_id, token=token, repository_id=repository.id, kind=JobKind(job.kind))
        bind_request_context(job_id=str(job_id), repository_id=str(run.repository_id))
        logger.info("job_started", kind=str(run.kind))

        heartbeat = asyncio.create_task(self._keep_alive(run))
        try:
            async with asyncio.timeout(self._settings.worker.job_soft_time_limit_s):
                await self._index(run)
        except LeaseLostError:
            logger.warning("job_lease_lost", stage=run.stage)
            return None
        except Exception as exc:
            await self._fail(run, exc)
            return JobStatus.FAILED
        finally:
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat
        logger.info("job_succeeded", timings=run.timings)
        return JobStatus.SUCCEEDED

    # --- stages ------------------------------------------------------------------------
    async def _index(self, run: _Run) -> None:
        async with self._sessions() as session:
            repository = await crud.get_repository(session, run.repository_id)
            previous = await crud.indexed_files(session, run.repository_id)

        await self._touch(run, stage="checkout")
        since = time.perf_counter()
        async with self._source.snapshot(repository) as snapshot:
            run.timed("checkout", since)
            await self._touch(run, stage="digest", timings=run.timings)
            since = time.perf_counter()
            digest = await GitIngestService(self._settings.ingestion).digest(
                snapshot.root, snapshot.tracked_files, subdirectory=repository.subdirectory,
                owner=repository.owner, repo=repository.name, ref=repository.branch, commit_sha=snapshot.commit.sha,
            )
            run.timed("digest", since)

        await self._touch(run, stage="analyze", timings=run.timings)
        since = time.perf_counter()
        identity = await self._embedder.start()
        collection = await self._store.ensure_collection(identity)
        facts = await asyncio.to_thread(_analyze, digest.files)
        edges = await asyncio.to_thread(
            build_graph, {path: fact.parsed for path, fact in facts.items()},
            go_module_paths((f.path, f.text) for f in digest.files),
        )
        diff = diff_files({f.path: f.content_hash for f in digest.files},
                          {path: row.content_hash for path, row in previous.items()})
        full_reason = await self._full_reason(run, repository, collection, previous)
        changed = {*diff.added, *diff.modified}
        to_index = list(digest.files) if full_reason else [f for f in digest.files if f.path in changed]
        run.timed("analyze", since)
        run.progress = {"files_total": len(digest.files), "files_to_index": len(to_index),
                        "chunks_total": 0, "chunks_done": 0}
        await self._touch(
            run, stage="embed", progress=run.progress, timings=run.timings,
            diff={**diff.counts(), "mode": "full" if full_reason else "incremental", "full_reason": full_reason},
        )
        logger.info("index_plan", mode="full" if full_reason else "incremental", full_reason=full_reason,
                    files_to_index=len(to_index), **diff.counts())

        since = time.perf_counter()
        context = RepositoryContext(str(repository.id), repository.owner, repository.name, repository.branch,
                                    snapshot.commit.sha)
        indexed = await self._index_files(run, context, to_index, facts, collection)
        run.timed("embed", since)

        await self._touch(run, stage="prune", progress=run.progress, timings=run.timings)
        since = time.perf_counter()
        scope = None if full_reason else [*diff.added, *diff.modified, *diff.deleted]
        stale = sorted(await self._store.point_ids(collection, str(repository.id), scope) - indexed.point_ids)
        await self._store.delete_points(collection, stale)
        run.timed("prune", since)

        await self._touch(run, stage="finalize", timings=run.timings)
        await self._finalize(
            run, repository, snapshot, digest, facts, edges, previous, {f.path for f in to_index}, indexed,
            collection=collection, identity=identity,
            stats={"mode": "full" if full_reason else "incremental", "full_reason": full_reason,
                   "points_deleted": len(stale)},
        )
        if repository.collection_name and repository.collection_name != collection:
            try:  # the repository's chunks from the previous embedding model
                await self._store.delete_repository(repository.collection_name, str(repository.id))
            except AppError as exc:
                logger.warning("old_collection_cleanup_failed", collection=repository.collection_name,
                               error=exc.message)

    async def _full_reason(
        self, run: _Run, repository: Repository, collection: str, previous: dict[str, IndexedFile]
    ) -> str | None:
        if run.kind == JobKind.FULL_REINDEX:
            return "requested"
        if previous and repository.collection_name != collection:
            return "embedding_model_changed"
        if previous and repository.index_version != INDEX_VERSION:
            return "index_version_changed"
        expected = sum(row.chunk_count for row in previous.values())
        actual = await self._store.count(collection, str(repository.id))
        if actual != expected:
            logger.warning("index_out_of_sync", expected_points=expected, actual_points=actual)
            return "index_out_of_sync"
        return None

    async def _index_files(
        self,
        run: _Run,
        context: RepositoryContext,
        files: Sequence[SourceFile],
        facts: dict[str, _FileFacts],
        collection: str,
    ) -> _Indexed:
        prepared = await asyncio.to_thread(self._prepare, context, files, facts, datetime.now(UTC))
        indexed = _Indexed(
            point_ids={chunk.metadata.chunk_id for chunk in prepared},
            chunk_counts=Counter(chunk.metadata.file_path for chunk in prepared),
            chunk_types=Counter(str(chunk.metadata.chunk_type) for chunk in prepared),
        )
        run.progress["chunks_total"] = len(prepared)
        for start in range(0, len(prepared), _EMBED_BATCH):
            batch = prepared[start:start + _EMBED_BATCH]
            result = await self._embedder.embed_documents([chunk.dense for chunk in batch])
            points = [
                IndexPoint(
                    id=chunk.metadata.chunk_id,
                    dense=vector,
                    sparse=chunk.sparse,
                    payload={**chunk.metadata.model_dump(mode="json"), "text": chunk.text, "embedding_truncated": cut},
                )
                for chunk, vector, cut in zip(batch, result.vectors, result.truncated, strict=True)
            ]
            await self._store.upsert(collection, points)
            indexed.cache_hits += result.cache_hits
            indexed.truncated += sum(result.truncated)
            run.progress["chunks_done"] = start + len(batch)
            await self._touch(run, progress=run.progress)
        return indexed

    def _prepare(
        self,
        context: RepositoryContext,
        files: Sequence[SourceFile],
        facts: dict[str, _FileFacts],
        indexed_at: datetime,
    ) -> list[_PreparedChunk]:
        chunker = Chunker(self._settings.chunking)
        prepared: list[_PreparedChunk] = []
        for source in files:
            fact = facts[source.path]
            for chunk in chunker.chunk_file(source.path, source.text, fact.language, fact.parsed):
                metadata = build_chunk_metadata(
                    context, chunk, language=fact.language, category=fact.category, tags=fact.parsed.tags,
                    line_numbers_exact=source.line_numbers_exact, indexed_at=indexed_at,
                )
                prepared.append(_PreparedChunk(
                    metadata=metadata,
                    text=chunk.text,
                    dense=dense_text(metadata, chunk.text),
                    sparse=encode_document(chunk.text, sparse_terms(metadata)),
                ))
        return prepared

    async def _finalize(
        self,
        run: _Run,
        repository: Repository,
        snapshot: Snapshot,
        digest: DigestResult,
        facts: dict[str, _FileFacts],
        edges: list[Edge],
        previous: dict[str, IndexedFile],
        indexed_paths: set[str],
        indexed: _Indexed,
        *,
        collection: str,
        identity: EmbeddingIdentity,
        stats: dict[str, Any],
    ) -> None:
        since = time.perf_counter()
        now = datetime.now(UTC)
        repository_id = repository.id
        file_rows: list[dict[str, Any]] = []
        for source in digest.files:
            fact = facts[source.path]
            old = previous.get(source.path)
            if source.path in indexed_paths or old is None:
                chunk_count, indexed_at = indexed.chunk_counts.get(source.path, 0), now
            else:
                chunk_count, indexed_at = old.chunk_count, old.indexed_at
            file_rows.append({
                "repository_id": repository_id, "path": source.path, "language": fact.language,
                "category": str(fact.category), "extension": file_extension(source.path)[:32],
                "size_bytes": source.size_bytes, "line_count": source.line_count, "content_hash": source.content_hash,
                "line_numbers_exact": source.line_numbers_exact, "chunk_count": chunk_count,
                "symbol_count": len(fact.parsed.symbols), "tags": sorted(fact.parsed.tags), "indexed_at": indexed_at,
            })
        symbol_rows = [
            {"repository_id": repository_id, "file_path": path, "name": symbol.name,
             "qualified_name": symbol.qualified_name, "kind": str(symbol.kind), "language": fact.language,
             "start_line": symbol.start_line, "end_line": symbol.end_line, "parent": symbol.parent,
             "signature": symbol.signature}
            for path, fact in facts.items() for symbol in fact.parsed.symbols
        ]
        edge_rows = [
            {"repository_id": repository_id, "kind": str(edge.kind), "source_path": edge.source_path,
             "source_symbol": edge.source_symbol, "line": edge.line, "target": edge.target,
             "target_path": edge.target_path, "target_symbol": edge.target_symbol,
             "resolution": str(edge.resolution) if edge.resolution else None, "detail": edge.detail}
            for edge in edges
        ]
        readme = _find_readme(digest.files, repository.subdirectory)

        async with self._sessions() as session, session.begin():
            job = await session.get(IngestionJob, run.job_id, with_for_update=True)
            if job is None or job.run_token != run.token or job.status != JobStatus.RUNNING:
                raise LeaseLostError
            repo = await session.get(Repository, repository_id, with_for_update=True, populate_existing=True)
            if repo is None:
                raise LeaseLostError  # deleted while indexing
            for model in (IndexedFile, CodeSymbol, CodeEdge):
                await session.execute(delete(model).where(model.repository_id == repository_id))
            for model, rows in ((IndexedFile, file_rows), (CodeSymbol, symbol_rows), (CodeEdge, edge_rows)):
                for start in range(0, len(rows), _INSERT_BATCH):
                    await session.execute(insert(model), rows[start:start + _INSERT_BATCH])

            if snapshot.metadata is not None:
                metadata = snapshot.metadata
                repo.description = metadata.description
                repo.default_branch = metadata.default_branch
                repo.visibility = metadata.visibility
                repo.size_kb = metadata.size_kb
                repo.github_metadata = github_metadata(metadata)
            if snapshot.languages:
                repo.languages = snapshot.languages
            repo.commit_sha = snapshot.commit.sha
            repo.commit_summary = snapshot.commit.summary
            repo.committed_at = snapshot.commit.committed_at
            repo.file_count = len(digest.files)
            repo.total_lines = digest.total_lines
            repo.chunk_count = sum(row["chunk_count"] for row in file_rows)
            repo.stats = _repository_stats(digest, facts, edges)
            repo.tree = digest.tree
            repo.digest_summary = digest.summary
            repo.readme_path = readme.path if readme else None
            repo.readme_excerpt = readme.text[:_README_EXCERPT_CHARS] if readme else None
            repo.collection_name = collection
            repo.embedding_model = identity.model
            repo.index_version = INDEX_VERSION
            repo.status = RepositoryStatus.READY
            repo.last_indexed_at = now
            repo.last_error = None

            run.timed("finalize", since)
            run.timings["total"] = round(time.perf_counter() - run.started, 2)
            job.status = JobStatus.SUCCEEDED
            job.stage = "done"
            job.finished_at = now
            job.heartbeat_at = now
            job.run_token = None
            job.progress = run.progress
            job.timings = run.timings
            job.stats = {
                **stats,
                "files_indexed": len(indexed_paths),
                "chunks_indexed": len(indexed.point_ids),
                "chunk_types": dict(indexed.chunk_types.most_common()),
                "embedding_cache_hits": indexed.cache_hits,
                "embedding_truncated": indexed.truncated,
                "embedding_model": identity.model,
                "collection": collection,
                "chunks_total": repo.chunk_count,
            }

    async def _fail(self, run: _Run, exc: Exception) -> None:
        if isinstance(exc, AppError):
            code, message = exc.code, exc.message
            logger.warning("job_failed", stage=run.stage, error_code=code, error=message)
        elif isinstance(exc, TimeoutError):
            code = "job_timeout"
            message = f"Indexing took longer than {self._settings.worker.job_soft_time_limit_s} s and was stopped."
            logger.warning("job_failed", stage=run.stage, error_code=code)
        else:
            code, message = "internal_error", f"Unexpected error ({type(exc).__name__}); see the worker logs."
            logger.error("job_failed_unexpectedly", stage=run.stage, exc_info=exc)
        run.timings["total"] = round(time.perf_counter() - run.started, 2)
        try:
            async with self._sessions() as session, session.begin():
                job = await session.get(IngestionJob, run.job_id, with_for_update=True)
                if job is None or job.run_token != run.token:
                    return
                job.status = JobStatus.FAILED
                job.stats = {**(job.stats or {}), "failed_stage": run.stage}
                job.stage = "failed"
                job.error = message[:4000]
                job.error_code = code
                job.finished_at = datetime.now(UTC)
                job.run_token = None
                job.timings = run.timings
                job.progress = run.progress
                repository = await session.get(Repository, run.repository_id, with_for_update=True)
                if repository is not None:
                    has_index = repository.last_indexed_at is not None
                    repository.status = RepositoryStatus.READY if has_index else RepositoryStatus.FAILED
                    repository.last_error = message[:4000]
        except Exception as record_error:
            logger.error("job_failure_not_recorded", exc_info=record_error)

    # --- lease -------------------------------------------------------------------------
    async def _touch(self, run: _Run, **values: Any) -> None:
        if run.lease_lost:
            raise LeaseLostError
        if "stage" in values:
            run.stage = values["stage"]
        async with self._sessions() as session, session.begin():
            if not await crud.touch_job(session, run.job_id, run.token, **values):
                run.lease_lost = True
                raise LeaseLostError

    async def _keep_alive(self, run: _Run) -> None:
        interval = max(1.0, self._settings.worker.heartbeat_timeout_s / 5)
        while not run.lease_lost:
            await asyncio.sleep(interval)
            try:
                async with self._sessions() as session, session.begin():
                    if not await crud.touch_job(session, run.job_id, run.token):
                        run.lease_lost = True
            except Exception as exc:  # a missed heartbeat is not fatal; the next one may succeed
                logger.warning("heartbeat_failed", error=str(exc)[:200])


def _analyze(files: Sequence[SourceFile]) -> dict[str, _FileFacts]:
    facts: dict[str, _FileFacts] = {}
    for source in files:
        language = detect_language(source.path)
        facts[source.path] = _FileFacts(
            language, classify_file(source.path, language), parse_source(source.text, language)
        )
    return facts


def _find_readme(files: Sequence[SourceFile], subdirectory: str) -> SourceFile | None:
    """The README at the root of the indexed tree, Markdown preferred."""
    prefix = f"{subdirectory}/" if subdirectory else ""
    candidates = []
    for source in files:
        if not source.path.startswith(prefix) or "/" in source.path[len(prefix):]:
            continue
        name = PurePosixPath(source.path)
        if name.stem.lower() == "readme" and name.suffix.lower() in _README_SUFFIXES:
            candidates.append((_README_SUFFIXES.index(name.suffix.lower()), source.path, source))
    return min(candidates, key=lambda item: item[:2])[2] if candidates else None


def _repository_stats(digest: DigestResult, facts: dict[str, _FileFacts], edges: list[Edge]) -> dict[str, Any]:
    languages: dict[str, dict[str, int]] = {}
    for source in digest.files:
        entry = languages.setdefault(facts[source.path].language, {"files": 0, "lines": 0})
        entry["files"] += 1
        entry["lines"] += source.line_count
    parsed = [fact.parsed for fact in facts.values()]
    return {
        "tracked_files": digest.tracked_file_count,
        "skipped_by_reason": digest.skipped_by_reason(),
        "gitingest_corrections": digest.corrections,
        "languages": dict(sorted(languages.items(), key=lambda item: -item[1]["lines"])),
        "categories": dict(Counter(str(fact.category) for fact in facts.values()).most_common()),
        "symbols_by_kind": dict(Counter(str(s.kind) for p in parsed for s in p.symbols).most_common()),
        "routes": sum(len(p.routes) for p in parsed),
        "files_with_syntax_errors": sum(p.has_errors for p in parsed),
        "graph": graph_stats(edges),
    }
