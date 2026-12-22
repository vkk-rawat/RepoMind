"""Celery application for background ingestion.

    # Linux and macOS (prefork pool: one process per concurrent job)
    uv run celery -A app.workers.celery_app worker --loglevel INFO --concurrency 2
    # Windows (Celery's prefork pool is unsupported there)
    uv run celery -A app.workers.celery_app worker --loglevel INFO --pool threads --concurrency 1

Tasks are acknowledged only after they finish (``acks_late``) and requeued if the worker
process dies, so a crash never loses a job: the redelivered task claims the job again once
its heartbeat has gone stale. Each process takes one task at a time, since indexing is long
and CPU-bound. The broker's visibility timeout is longer than the hard time limit, so a
running task is never redelivered while it is still running.
"""

from __future__ import annotations

from typing import Any

from celery import Celery, signals

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging

QUEUE = "repomind"


def create_celery_app(settings: Settings) -> Celery:
    app = Celery("repomind", broker=settings.worker.broker_url or settings.redis.url,
                 include=["app.workers.ingestion_worker"])
    app.conf.update(
        task_default_queue=QUEUE,
        task_serializer="json",
        accept_content=["json"],
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,
        task_ignore_result=True,
        # Hard limit (prefork pool only). The pipeline stops itself earlier, at
        # WORKER_JOB_SOFT_TIME_LIMIT_S, and records the failure.
        task_time_limit=settings.worker.job_time_limit_s,
        broker_transport_options={"visibility_timeout": settings.worker.job_time_limit_s + 600},
        broker_connection_retry_on_startup=True,
        worker_hijack_root_logger=False,
        worker_redirect_stdouts=False,
    )
    return app


celery_app = create_celery_app(get_settings())


@signals.setup_logging.connect
def _configure_logging(**_kwargs: Any) -> None:
    # Connecting this signal stops Celery from configuring logging itself.
    settings = get_settings()
    configure_logging(settings.app.log_level, json=settings.app.log_json)
