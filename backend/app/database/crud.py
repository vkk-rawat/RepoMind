"""Database operations shared by the API, the CLI and the worker.

Job lifecycle: ``create_job`` inserts a queued job (a partial unique index allows one queued
or running job per repository); a worker ``claim_job``s it, which sets a fresh lease token;
every progress update goes through ``touch_job``, which also checks the token. A running job
whose heartbeat is older than the timeout is abandoned: another worker may claim it, and
``fail_abandoned_jobs`` marks it failed before a new job is created.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, NotFoundError
from app.database.models import (
    IndexedFile,
    IngestionJob,
    JobKind,
    JobStatus,
    Repository,
    RepositoryStatus,
)

_ACTIVE = (JobStatus.QUEUED, JobStatus.RUNNING)


async def get_repository(session: AsyncSession, repository_id: uuid.UUID) -> Repository:
    repository = await session.get(Repository, repository_id)
    if repository is None:
        raise NotFoundError(f"Repository {repository_id} not found.", code="repository_not_found")
    return repository


async def find_repository(
    session: AsyncSession, *, owner: str, name: str, branch: str, subdirectory: str
) -> Repository | None:
    return await session.scalar(
        select(Repository).where(
            Repository.owner == owner,
            Repository.name == name,
            Repository.branch == branch,
            Repository.subdirectory == subdirectory,
        )
    )


async def get_job(session: AsyncSession, job_id: uuid.UUID) -> IngestionJob:
    job = await session.get(IngestionJob, job_id)
    if job is None:
        raise NotFoundError(f"Ingestion job {job_id} not found.", code="job_not_found")
    return job


async def active_job(session: AsyncSession, repository_id: uuid.UUID) -> IngestionJob | None:
    return await session.scalar(
        select(IngestionJob).where(IngestionJob.repository_id == repository_id, IngestionJob.status.in_(_ACTIVE))
    )


def _stale(heartbeat_timeout_s: int) -> Any:
    # Compared with the database clock, which also stamps every heartbeat.
    return or_(
        IngestionJob.heartbeat_at.is_(None),
        IngestionJob.heartbeat_at < func.now() - timedelta(seconds=heartbeat_timeout_s),
    )


async def fail_abandoned_jobs(session: AsyncSession, repository_id: uuid.UUID, *, heartbeat_timeout_s: int) -> int:
    """Mark running jobs without a recent heartbeat as failed. Returns how many."""
    result = await session.execute(
        update(IngestionJob)
        .where(
            IngestionJob.repository_id == repository_id,
            IngestionJob.status == JobStatus.RUNNING,
            _stale(heartbeat_timeout_s),
        )
        .values(
            status=JobStatus.FAILED, stage="failed", run_token=None, finished_at=func.now(),
            error_code="job_abandoned",
            error=f"The worker stopped reporting progress for more than {heartbeat_timeout_s} s.",
        )
    )
    abandoned = result.rowcount or 0  # type: ignore[attr-defined]
    if abandoned:
        repository = await get_repository(session, repository_id)
        repository.status = RepositoryStatus.READY if repository.last_indexed_at else RepositoryStatus.FAILED
    return abandoned


async def create_job(
    session: AsyncSession, repository: Repository, kind: JobKind, *, request_id: str | None = None
) -> IngestionJob:
    job = IngestionJob(id=uuid.uuid4(), repository_id=repository.id, kind=kind, request_id=request_id)
    job.celery_task_id = str(job.id)  # the job ID doubles as the Celery task ID
    try:
        async with session.begin_nested():
            session.add(job)
    except IntegrityError as exc:
        existing = await active_job(session, repository.id)
        raise ConflictError(
            "An indexing job is already queued or running for this repository.",
            details={"job_id": str(existing.id) if existing else None},
        ) from exc
    return job


async def claim_job(session: AsyncSession, job_id: uuid.UUID, *, heartbeat_timeout_s: int) -> uuid.UUID | None:
    """Atomically take a queued (or abandoned) job. Returns the lease token, or None."""
    token = uuid.uuid4()
    claimed = await session.scalar(
        update(IngestionJob)
        .where(
            IngestionJob.id == job_id,
            or_(
                IngestionJob.status == JobStatus.QUEUED,
                and_(IngestionJob.status == JobStatus.RUNNING, _stale(heartbeat_timeout_s)),
            ),
        )
        .values(
            status=JobStatus.RUNNING, run_token=token, stage="starting", started_at=func.now(),
            heartbeat_at=func.now(), error=None, error_code=None,
        )
        .returning(IngestionJob.id)
    )
    return token if claimed is not None else None


async def touch_job(session: AsyncSession, job_id: uuid.UUID, token: uuid.UUID, **values: Any) -> bool:
    """Record a heartbeat (and any other column values) if the lease is still ours."""
    result = await session.execute(
        update(IngestionJob)
        .where(IngestionJob.id == job_id, IngestionJob.run_token == token, IngestionJob.status == JobStatus.RUNNING)
        .values(heartbeat_at=func.now(), **values)
    )
    return (result.rowcount or 0) == 1  # type: ignore[attr-defined]


async def indexed_files(session: AsyncSession, repository_id: uuid.UUID) -> dict[str, IndexedFile]:
    rows = await session.scalars(select(IndexedFile).where(IndexedFile.repository_id == repository_id))
    return {row.path: row for row in rows}
