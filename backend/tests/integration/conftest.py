from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import BACKEND_DIR, DatabaseSettings
from app.database.session import create_engine, create_session_factory

# docker-compose creates this database next to the development one (scripts/postgres-init).
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://repomind:repomind@localhost:5432/repomind_test"
)


def _probe(url: str) -> str | None:
    """Return why the database can't be used, or None when it accepts connections."""

    async def connect() -> None:
        engine = create_async_engine(url, poolclass=NullPool, connect_args={"timeout": 5})
        try:
            async with engine.connect() as connection:
                await connection.execute(text("select 1"))
        finally:
            await engine.dispose()

    try:
        # A fresh loop in another thread, so pytest-asyncio's loops are left alone.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(asyncio.run, connect()).result(timeout=30)
    except Exception as exc:
        return f"{exc.__class__.__name__}: {exc}"
    return None


@pytest.fixture(scope="session")
def database_url() -> str:
    """The test database, migrated to the latest revision with the real Alembic CLI."""
    reason = _probe(TEST_DATABASE_URL)
    if reason is not None:
        pytest.skip(f"PostgreSQL test database unavailable ({reason})")
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-x", f"db_url={TEST_DATABASE_URL}", "upgrade", "head"],
        cwd=BACKEND_DIR,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(f"alembic upgrade failed:\n{result.stderr}")
    return TEST_DATABASE_URL


@pytest.fixture
async def db_session(database_url: str) -> AsyncIterator[AsyncSession]:
    engine = create_engine(DatabaseSettings(_env_file=None, url=database_url))
    async with engine.begin() as connection:
        await connection.execute(text("TRUNCATE repositories CASCADE"))
    async with create_session_factory(engine)() as session:
        yield session
    await engine.dispose()
