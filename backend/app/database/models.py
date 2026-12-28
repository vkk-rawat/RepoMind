"""SQLAlchemy models for application metadata.

Chunk text and vectors live in Qdrant. PostgreSQL holds repositories, ingestion jobs,
per-file index state (for incremental indexing and the explorer), the code graph, and
later conversations.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSONB}  # noqa: RUF012 - SQLAlchemy reads this class attribute


class RepositoryStatus(StrEnum):
    PENDING = "pending"  # registered, never indexed
    INDEXING = "indexing"  # a job is running
    READY = "ready"  # has a usable index (a later failed sync keeps it ready)
    FAILED = "failed"  # first indexing failed; nothing to query


class JobKind(StrEnum):
    INITIAL = "initial"
    INCREMENTAL = "incremental"
    FULL_REINDEX = "full_reindex"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def _now_column(**kwargs: Any) -> Any:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), **kwargs)


class Repository(Base):
    __tablename__ = "repositories"
    __table_args__ = (UniqueConstraint("owner", "name", "branch", "subdirectory", name="uq_repository_source"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    owner: Mapped[str] = mapped_column(String(100))
    name: Mapped[str] = mapped_column(String(200))
    branch: Mapped[str] = mapped_column(String(255))
    ref_type: Mapped[str] = mapped_column(String(16), default="branch")
    subdirectory: Mapped[str] = mapped_column(String(1024), default="")
    url: Mapped[str] = mapped_column(Text)
    default_branch: Mapped[str | None] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(Text)
    visibility: Mapped[str] = mapped_column(String(16), default="public")
    size_kb: Mapped[int | None] = mapped_column(Integer)
    languages: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Stars, topics, license, archived/fork flags, pushed_at.
    github_metadata: Mapped[dict[str, Any]] = mapped_column(default=dict)

    commit_sha: Mapped[str | None] = mapped_column(String(64))
    commit_summary: Mapped[str | None] = mapped_column(Text)
    committed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    status: Mapped[str] = mapped_column(String(16), default=RepositoryStatus.PENDING, index=True)
    file_count: Mapped[int] = mapped_column(Integer, default=0)
    total_lines: Mapped[int] = mapped_column(Integer, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    # Skipped files by reason, decoding corrections, lines per language and category.
    stats: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # GitIngest output: the directory tree and the digest summary.
    tree: Mapped[str | None] = mapped_column(Text)
    digest_summary: Mapped[str | None] = mapped_column(Text)
    readme_path: Mapped[str | None] = mapped_column(Text)
    readme_excerpt: Mapped[str | None] = mapped_column(Text)
    last_error: Mapped[str | None] = mapped_column(Text)
    # Where the chunks are and what made them: queries must embed with the same model, and
    # a change of collection or index version makes the next sync a full reindex.
    collection_name: Mapped[str | None] = mapped_column(String(255))
    embedding_model: Mapped[str | None] = mapped_column(String(255))
    index_version: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = _now_column()
    updated_at: Mapped[datetime] = _now_column(onupdate=func.now())
    last_indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        # At most one queued or running job per repository.
        Index(
            "uq_ingestion_jobs_active_repository", "repository_id", unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    repository_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("repositories.id", ondelete="CASCADE"), index=True
    )
    kind: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.QUEUED, index=True)
    stage: Mapped[str] = mapped_column(String(32), default="queued")
    # {"files_total", "files_done", "chunks_total", "chunks_embedded"}
    progress: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # {"added", "modified", "deleted", "unchanged"} file counts
    diff: Mapped[dict[str, Any]] = mapped_column(default=dict)
    # Seconds per stage.
    timings: Mapped[dict[str, Any]] = mapped_column(default=dict)
    stats: Mapped[dict[str, Any]] = mapped_column(default=dict)
    error: Mapped[str | None] = mapped_column(Text)
    error_code: Mapped[str | None] = mapped_column(String(64))
    celery_task_id: Mapped[str | None] = mapped_column(String(255))
    request_id: Mapped[str | None] = mapped_column(String(64))
    # Lease of the worker running the job: set when it claims the job, checked by every
    # heartbeat and by the final commit, so a run that lost its lease can't overwrite another.
    run_token: Mapped[uuid.UUID | None] = mapped_column()

    created_at: Mapped[datetime] = _now_column()
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IndexedFile(Base):
    __tablename__ = "indexed_files"

    repository_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("repositories.id", ondelete="CASCADE"), primary_key=True
    )
    path: Mapped[str] = mapped_column(Text, primary_key=True)
    language: Mapped[str] = mapped_column(String(32))
    category: Mapped[str] = mapped_column(String(16))
    extension: Mapped[str] = mapped_column(String(32), default="")
    size_bytes: Mapped[int] = mapped_column(Integer)
    line_count: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    line_numbers_exact: Mapped[bool] = mapped_column(Boolean, default=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    symbol_count: Mapped[int] = mapped_column(Integer, default=0)
    # Parser tags: "database" (imports a database library), "http_routes" (registers routes).
    tags: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default=text("'[]'::jsonb"))
    indexed_at: Mapped[datetime] = _now_column()


class CodeSymbol(Base):
    """A definition found by the parser. Rebuilt for the whole repository by each indexing run."""

    __tablename__ = "code_symbols"
    __table_args__ = (
        Index("ix_code_symbols_repository_name", "repository_id", "name"),
        Index("ix_code_symbols_repository_file", "repository_id", "file_path"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    repository_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("repositories.id", ondelete="CASCADE"))
    file_path: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    qualified_name: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(16))
    language: Mapped[str] = mapped_column(String(32))
    start_line: Mapped[int] = mapped_column(Integer)
    end_line: Mapped[int] = mapped_column(Integer)
    parent: Mapped[str | None] = mapped_column(Text)
    signature: Mapped[str] = mapped_column(Text, default="")


class CodeEdge(Base):
    """An import, call, inheritance or route relationship (see app/ingestion/graph.py).

    ``resolution`` says how the target was found; NULL means unresolved (usually a library).
    """

    __tablename__ = "code_edges"
    __table_args__ = (
        Index("ix_code_edges_source", "repository_id", "source_path", "source_symbol"),
        Index("ix_code_edges_target", "repository_id", "target_path", "target_symbol"),
        Index("ix_code_edges_kind", "repository_id", "kind"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    repository_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("repositories.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(16))
    source_path: Mapped[str] = mapped_column(Text)
    source_symbol: Mapped[str | None] = mapped_column(Text)
    line: Mapped[int] = mapped_column(Integer)
    target: Mapped[str] = mapped_column(Text)
    target_path: Mapped[str | None] = mapped_column(Text)
    target_symbol: Mapped[str | None] = mapped_column(Text)
    resolution: Mapped[str | None] = mapped_column(String(16))
    detail: Mapped[str | None] = mapped_column(Text)
