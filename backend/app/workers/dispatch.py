"""Hand queued jobs to the worker."""

from __future__ import annotations

import uuid
from typing import Protocol

from app.core.exceptions import UpstreamError


class JobDispatcher(Protocol):
    def dispatch(self, job_id: uuid.UUID, *, request_id: str | None = None) -> None: ...


class CeleryDispatcher:
    """Sends the indexing task to the Celery broker. Blocking: call it from a thread in async code.

    The job ID is the task ID. Sending a job twice is harmless: only one run can claim it.
    """

    def dispatch(self, job_id: uuid.UUID, *, request_id: str | None = None) -> None:
        from app.workers.ingestion_worker import index_repository

        try:
            index_repository.apply_async(
                args=[str(job_id)], kwargs={"request_id": request_id}, task_id=str(job_id),
                retry=True, retry_policy={"max_retries": 3, "interval_start": 0.5, "interval_step": 1.0,
                                          "interval_max": 3.0},
            )
        except Exception as exc:  # kombu raises OperationalError subclasses when the broker is down
            raise UpstreamError(
                "The job queue (Redis) is unavailable. The job stays queued and is sent again on the next request.",
                code="queue_unavailable",
            ) from exc
