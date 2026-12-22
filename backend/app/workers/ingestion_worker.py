"""The indexing task, and the function that runs a job with its own connections.

Each task runs in its own event loop (``asyncio.run``), so database, Redis and Qdrant
connections are created per job and closed after it. A local embedding model is loaded once
per worker process and reused.
"""

from __future__ import annotations

import asyncio
import uuid

from app.core.config import Settings, get_settings
from app.core.logging import bind_request_context, clear_request_context
from app.core.redis import create_redis
from app.database.models import JobStatus
from app.database.session import create_engine, create_session_factory
from app.embeddings.embedding_service import EmbeddingService
from app.ingestion.pipeline import IndexingPipeline
from app.ingestion.source import GitHubSource
from app.vectorstore.qdrant_store import QdrantStore
from app.workers.celery_app import celery_app


async def run_job(job_id: uuid.UUID, settings: Settings | None = None) -> JobStatus | None:
    settings = settings or get_settings()
    engine = create_engine(settings.database, null_pool=True)
    redis = create_redis(settings.redis)
    store = QdrantStore.connect(settings.qdrant)
    try:
        pipeline = IndexingPipeline(
            settings,
            create_session_factory(engine),
            EmbeddingService(settings.embedding, redis=redis),
            store,
            GitHubSource(settings.github, settings.ingestion),
        )
        return await pipeline.run(job_id)
    finally:
        await store.close()
        await redis.aclose()
        await engine.dispose()


@celery_app.task(name="repomind.index_repository")
def index_repository(job_id: str, request_id: str | None = None) -> str | None:
    bind_request_context(job_id=job_id, request_id=request_id)
    try:
        status = asyncio.run(run_job(uuid.UUID(job_id)))
        return str(status) if status else None
    finally:
        clear_request_context()
