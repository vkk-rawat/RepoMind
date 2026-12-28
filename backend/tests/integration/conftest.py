from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from qdrant_client import AsyncQdrantClient, QdrantClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import BACKEND_DIR, DatabaseSettings, QdrantSettings
from app.database.session import create_engine, create_session_factory
from app.vectorstore.qdrant_store import QdrantStore

# docker-compose creates this database next to the development one (scripts/postgres-init).
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+asyncpg://repomind:repomind@127.0.0.1:5432/repomind_test"
)
TEST_QDRANT_URL = os.environ.get("TEST_QDRANT_URL", "http://127.0.0.1:6333")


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


@pytest.fixture
async def session_factory(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_engine(DatabaseSettings(_env_file=None, url=database_url))
    async with engine.begin() as connection:
        await connection.execute(text("TRUNCATE repositories CASCADE"))
    yield create_session_factory(engine)
    await engine.dispose()


def _qdrant_unavailable(url: str) -> str | None:
    try:
        response = httpx.get(f"{url}/readyz", timeout=3)
    except httpx.HTTPError as exc:
        return f"{exc.__class__.__name__}: {exc}"
    return None if response.status_code == 200 else f"HTTP {response.status_code}"


@pytest.fixture(scope="session")
def qdrant_server_prefix() -> Iterator[str]:
    """Collection prefix shared by server tests in this session (each test uses its own
    repository IDs). Creating a collection's payload indexes takes the server ~8 s, so
    collections are reused rather than created per test, and deleted at the end."""
    reason = _qdrant_unavailable(TEST_QDRANT_URL)
    if reason is not None:
        pytest.skip(f"Qdrant server unavailable ({reason})")
    prefix = f"test-{uuid.uuid4().hex[:10]}"
    yield prefix
    client = QdrantClient(url=TEST_QDRANT_URL, timeout=30)
    for collection in client.get_collections().collections:
        if collection.name.startswith(prefix):
            client.delete_collection(collection.name)
    client.close()


@pytest.fixture(params=["memory", "server"])
async def qdrant_store(request: pytest.FixtureRequest) -> AsyncIterator[QdrantStore]:
    """A store on Qdrant's in-process mode (fresh per test) and on the real server."""
    if request.param == "memory":
        client = AsyncQdrantClient(location=":memory:")
        prefix = "test"
    else:
        prefix = request.getfixturevalue("qdrant_server_prefix")
        client = AsyncQdrantClient(url=TEST_QDRANT_URL, timeout=30)
    store = QdrantStore(client, QdrantSettings(_env_file=None, collection_prefix=prefix))
    try:
        yield store
    finally:
        await store.close()
