"""SQLAlchemy models for application metadata.

Chunk text and vectors live in Qdrant. PostgreSQL holds repositories, ingestion jobs,
per-file index state (for incremental indexing and the explorer), and later the code
graph and conversations.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, func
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

    created_at: Mapped[datetime] = _now_column()
    updated_at: Mapped[datetime] = _now_column(onupdate=func.now())
    last_indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"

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
    indexed_at: Mapped[datetime] = _now_column()
