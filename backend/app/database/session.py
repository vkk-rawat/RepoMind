"""Async engine and session factories."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import DatabaseSettings


def create_engine(settings: DatabaseSettings, *, null_pool: bool = False) -> AsyncEngine:
    """Create an engine.

    ``null_pool=True`` is for Celery tasks: each task runs its own event loop, and asyncpg
    connections can't be shared across loops, so pooled connections must not outlive a task.
    """
    if null_pool:
        return create_async_engine(settings.url, echo=settings.echo, poolclass=NullPool)
    return create_async_engine(
        settings.url,
        echo=settings.echo,
        pool_size=settings.pool_size,
        max_overflow=settings.max_overflow,
        pool_pre_ping=True,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)
