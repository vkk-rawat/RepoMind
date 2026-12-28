"""Redis client factory (embedding cache, rate limits; Celery uses its own connection)."""

from __future__ import annotations

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialBackoff

from app.core.config import RedisSettings


def create_redis(settings: RedisSettings) -> Redis:
    """A bytes client that fails fast (short timeouts, one quick retry), so an unreachable
    Redis degrades the cache instead of stalling indexing or queries."""
    return Redis.from_url(
        settings.url,
        socket_timeout=3,
        socket_connect_timeout=3,
        health_check_interval=30,
        retry=Retry(ExponentialBackoff(cap=0.5, base=0.1), retries=1),
    )
