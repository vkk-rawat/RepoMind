"""The indexing pipeline end to end: PostgreSQL, Qdrant (in-process and server), a Redis
cache (fakeredis), a deterministic embedding model and a repository served from disk."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import fakeredis
import pytest
from qdrant_client import models
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import IngestionSettings
from app.core.exceptions import ConflictError, GitOperationError
from app.database import crud
from app.database.models import (
    CodeEdge,
    CodeSymbol,
    IndexedFile,
    IngestionJob,
    JobKind,
    JobStatus,
    Repository,
    RepositoryStatus,
)
from app.embeddings.embedding_service import EmbeddingIdentity, EmbeddingService
from app.ingestion.pipeline import IndexingPipeline
from app.ingestion.registration import request_indexing
from app.vectorstore.qdrant_store import DENSE_VECTOR, QdrantStore, collection_metadata, repository_filter
from tests.support import DirectorySource, HashEmbedding, hash_backend, isolated_settings

pytestmark = pytest.mark.integration

BIG_MODULE = "\n\n".join(
    f"def handler_{i}(request):\n"
    f"    \"\"\"Handle request kind {i}.\"\"\"\n"
    + "".join(f"    value_{j} = request.get('field_{i}_{j}')\n" for j in range(12))
    + f"    return {{'kind': {i}}}\n"
    for i in range(40)
) + "\n"

FILES = {
    "README.md": "# Shop\n\nA small shop service.\n\n## Setup\n\nRun `make dev`.\n\n## Auth\n\nSee auth.service.\n",
    "src/shop/auth/service.py": (
        '"""Authentication."""\nimport hashlib\n\n\n'
        "class AuthService:\n"
        "    def __init__(self, users):\n        self.users = users\n\n"
        "    def authenticate_user(self, name, password):\n"
        "        user = self.users.get(name)\n"
        "        return user if user and user.password_hash == hash_password(password) else None\n\n\n"
        "def hash_password(password):\n    return hashlib.sha256(password.encode()).hexdigest()\n"
    ),
    "src/shop/api/routes.py": (
        "from fastapi import APIRouter\n\nfrom shop.auth.service import AuthService\n\n"
        "router = APIRouter()\n\n\n"
        '@router.post("/login")\n'
        "def login(name: str, password: str):\n"
        "    return AuthService({}).authenticate_user(name, password)\n"
    ),
    "src/shop/handlers.py": BIG_MODULE,
    "web/src/client.ts": (
        "export async function login(name: string, password: string): Promise<Response> {\n"
        "  return fetch('/login', { method: 'POST', body: JSON.stringify({ name, password }) });\n}\n"
    ),
    "docs/guide.md": "# Guide\n\n## Deploy\n\nUse the Dockerfile.\n",
    "config/settings.yaml": "database:\n  url: postgres://localhost/shop\n",
    "Dockerfile": "FROM python:3.12-slim\nCOPY . /app\n",
    "package-lock.json": "{}\n",  # excluded by default
}
INDEXED = sorted(set(FILES) - {"package-lock.json"})
SPEC_FIELDS = {
    "repository_id", "repository_owner", "repository_name", "branch", "commit_sha", "file_path", "file_extension",
    "programming_language", "chunk_id", "chunk_type", "symbol_name", "start_line", "end_line", "content_hash",
    "indexed_at",
}
MODEL = "test/hash-embedding"


@dataclass
class Harness:
    sessions: async_sessionmaker[AsyncSession]
    store: QdrantStore
    source: DirectorySource
    root: Path
    model: HashEmbedding
    redis: Any
    settings: Any

    def pipeline(self, model_name: str = MODEL, source: Any = None) -> IndexingPipeline:
        embedder = EmbeddingService(self.settings.embedding, redis=self.redis,
                                    backend=hash_backend(self.model, model_name=model_name))
        return IndexingPipeline(self.settings, self.sessions, embedder, self.store, source or self.source)

    async def register(self) -> uuid.UUID:
        async with self.sessions() as session, session.begin():
            repository = Repository(owner="acme", name=f"shop-{uuid.uuid4().hex[:6]}", branch="main",
                                    url="https://github.com/acme/shop")
            session.add(repository)
        return repository.id

    async def queue(self, repository_id: uuid.UUID, *, full: bool = False) -> uuid.UUID:
        async with self.sessions() as session, session.begin():
            repository = await crud.get_repository(session, repository_id)
            job, _ = await request_indexing(session, repository, full=full, heartbeat_timeout_s=300)
        return job.id

    async def index(self, repository_id: uuid.UUID, *, full: bool = False, model_name: str = MODEL) -> IngestionJob:
        job_id = await self.queue(repository_id, full=full)
        await self.pipeline(model_name).run(job_id)
        return await self.job(job_id)

    async def job(self, job_id: uuid.UUID) -> IngestionJob:
        async with self.sessions() as session:
            return await crud.get_job(session, job_id)

    async def repository(self, repository_id: uuid.UUID) -> Repository:
        async with self.sessions() as session:
            return await crud.get_repository(session, repository_id)

    async def files(self, repository_id: uuid.UUID) -> dict[str, IndexedFile]:
        async with self.sessions() as session:
            return await crud.indexed_files(session, repository_id)

    async def points(self, repository: Repository) -> dict[str, dict[str, Any]]:
        assert repository.collection_name
        points, _ = await self.store.client.scroll(
            repository.collection_name, scroll_filter=repository_filter(str(repository.id)), limit=10_000,
            with_payload=True,
        )
        return {str(p.id): p.payload or {} for p in points}

    def embedded(self) -> list[str]:
        return [text for text in self.model.texts if text != "dimension probe"]


@pytest.fixture
def harness(tmp_path: Path, session_factory: async_sessionmaker[AsyncSession], qdrant_store: QdrantStore) -> Harness:
    root = tmp_path / "repo"
    for path, text in FILES.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8", newline="\n")
    settings = isolated_settings(ingestion=IngestionSettings(_env_file=None, workspace_dir=tmp_path / "workspaces"))
    return Harness(session_factory, qdrant_store, DirectorySource(root), root, HashEmbedding(),
                   fakeredis.FakeAsyncRedis(), settings)


async def test_initial_index_then_an_unchanged_sync_embeds_nothing(harness: Harness) -> None:
    repository_id = await harness.register()
    job = await harness.index(repository_id)
    assert job.status == JobStatus.SUCCEEDED, job.error
    assert job.kind == JobKind.INITIAL and job.stage == "done" and job.run_token is None
    assert job.diff == {"added": len(INDEXED), "modified": 0, "deleted": 0, "unchanged": 0,
                        "mode": "incremental", "full_reason": None}
    assert set(job.timings) >= {"checkout", "digest", "analyze", "embed", "prune", "finalize", "total"}

    repository = await harness.repository(repository_id)
    assert repository.status == RepositoryStatus.READY and repository.last_indexed_at is not None
    assert repository.collection_name == harness.store.collection_for(EmbeddingIdentity("huggingface", MODEL, 16))
    assert repository.embedding_model == MODEL and repository.commit_sha
    assert repository.readme_path == "README.md" and repository.readme_excerpt.startswith("# Shop")
    assert repository.tree and repository.digest_summary
    assert repository.stats["skipped_by_reason"] == {"excluded": 1}

    files = await harness.files(repository_id)
    assert sorted(files) == INDEXED
    assert files["src/shop/handlers.py"].chunk_count > 1  # split along function boundaries
    points = await harness.points(repository)
    assert len(points) == repository.chunk_count == sum(f.chunk_count for f in files.values())
    assert job.stats["chunks_indexed"] == len(points) and job.stats["files_indexed"] == len(INDEXED)
    for payload in points.values():
        assert SPEC_FIELDS <= payload.keys()
        assert payload["commit_sha"] == repository.commit_sha and payload["text"]
    auth = next(p for p in points.values() if p["file_path"] == "src/shop/auth/service.py")
    assert auth["programming_language"] == "python" and "AuthService.authenticate_user" in auth["symbols"]

    async with harness.sessions() as session:
        symbols = (await session.scalars(select(CodeSymbol.qualified_name).where(
            CodeSymbol.repository_id == repository_id))).all()
        callers = (await session.scalars(select(CodeEdge.source_symbol).where(
            CodeEdge.repository_id == repository_id, CodeEdge.target_symbol == "AuthService.authenticate_user"))).all()
    assert "hash_password" in symbols and "handler_39" in symbols
    assert "login" in callers

    harness.model.texts.clear()
    again = await harness.index(repository_id)
    assert again.status == JobStatus.SUCCEEDED and again.kind == JobKind.INCREMENTAL
    assert again.diff["unchanged"] == len(INDEXED) and again.stats["chunks_indexed"] == 0
    assert again.stats["points_deleted"] == 0
    assert harness.embedded() == []
    assert await harness.points(await harness.repository(repository_id)) == points  # untouched, not rewritten


async def test_a_sync_reindexes_only_added_modified_and_deleted_files(harness: Harness) -> None:
    repository_id = await harness.register()
    await harness.index(repository_id)
    before = await harness.points(await harness.repository(repository_id))
    old_auth_ids = {i for i, p in before.items() if p["file_path"] == "src/shop/auth/service.py"}

    (harness.root / "src/shop/auth/service.py").write_text(
        FILES["src/shop/auth/service.py"] + "\n\ndef revoke(token):\n    return token.revoke()\n", encoding="utf-8"
    )
    (harness.root / "src/shop/auth/tokens.py").write_text("def issue_token(user):\n    return f'token-{user}'\n")
    (harness.root / "docs/guide.md").unlink()
    harness.model.texts.clear()

    job = await harness.index(repository_id)
    assert job.status == JobStatus.SUCCEEDED, job.error
    assert job.diff == {"added": 1, "modified": 1, "deleted": 1, "unchanged": len(INDEXED) - 2,
                        "mode": "incremental", "full_reason": None}
    assert job.stats["files_indexed"] == 2
    assert {text.split(" ", 1)[0] for text in harness.embedded()} == {
        "src/shop/auth/service.py", "src/shop/auth/tokens.py"
    }

    repository = await harness.repository(repository_id)
    after = await harness.points(repository)
    assert {p["file_path"] for p in after.values()} == (set(INDEXED) - {"docs/guide.md"}) | {"src/shop/auth/tokens.py"}
    assert old_auth_ids.isdisjoint(after)  # the modified file's old chunks were pruned
    unchanged = {i: p for i, p in before.items() if p["file_path"] not in {"src/shop/auth/service.py", "docs/guide.md"}}
    assert all(after[i] == payload for i, payload in unchanged.items())
    files = await harness.files(repository_id)
    assert len(after) == repository.chunk_count == sum(f.chunk_count for f in files.values())
    assert job.stats["points_deleted"] == len(old_auth_ids) + sum(
        1 for p in before.values() if p["file_path"] == "docs/guide.md"
    )
    async with harness.sessions() as session:
        assert await session.scalar(select(func.count()).select_from(CodeSymbol).where(
            CodeSymbol.repository_id == repository_id, CodeSymbol.name == "issue_token")) == 1


async def test_full_reindex_rewrites_every_chunk_through_the_cache(harness: Harness) -> None:
    repository_id = await harness.register()
    first = await harness.index(repository_id)
    harness.model.texts.clear()
    job = await harness.index(repository_id, full=True)
    assert job.status == JobStatus.SUCCEEDED, job.error
    assert job.kind == JobKind.FULL_REINDEX and job.diff["mode"] == "full" and job.stats["full_reason"] == "requested"
    assert job.stats["files_indexed"] == len(INDEXED)
    assert job.stats["chunks_indexed"] == first.stats["chunks_indexed"]
    assert job.stats["embedding_cache_hits"] == job.stats["chunks_indexed"]
    assert harness.embedded() == []
    repository = await harness.repository(repository_id)
    assert len(await harness.points(repository)) == repository.chunk_count


async def test_a_collection_built_for_another_model_is_refused(harness: Harness) -> None:
    identity = EmbeddingIdentity("huggingface", "test/mismatched-model", 16)
    await harness.store.client.create_collection(
        harness.store.collection_for(identity),
        vectors_config={DENSE_VECTOR: models.VectorParams(size=16, distance=models.Distance.COSINE)},
        metadata={**collection_metadata(identity), "embedding_model": "something-else"},
    )
    repository_id = await harness.register()
    job = await harness.index(repository_id, model_name="test/mismatched-model")
    assert job.status == JobStatus.FAILED and job.error_code == "reindex_required"
    assert job.stats["failed_stage"] == "analyze"
    repository = await harness.repository(repository_id)
    assert repository.status == RepositoryStatus.FAILED and "different embedding model" in repository.last_error


async def test_an_index_out_of_sync_with_postgres_is_rebuilt(harness: Harness) -> None:
    repository_id = await harness.register()
    await harness.index(repository_id)
    repository = await harness.repository(repository_id)
    lost = sorted(await harness.points(repository))[:3]
    await harness.store.delete_points(repository.collection_name, lost)

    job = await harness.index(repository_id)
    assert job.status == JobStatus.SUCCEEDED and job.stats["full_reason"] == "index_out_of_sync"
    assert set(lost) <= set(await harness.points(repository))


async def test_changing_the_embedding_model_moves_the_repository_to_a_new_collection(harness: Harness) -> None:
    repository_id = await harness.register()
    await harness.index(repository_id)
    old_collection = (await harness.repository(repository_id)).collection_name

    job = await harness.index(repository_id, model_name="test/other-model")
    assert job.status == JobStatus.SUCCEEDED, job.error
    assert job.stats["full_reason"] == "embedding_model_changed"
    repository = await harness.repository(repository_id)
    assert repository.collection_name != old_collection and repository.embedding_model == "test/other-model"
    assert await harness.store.count(repository.collection_name, str(repository_id)) == repository.chunk_count
    assert await harness.store.count(old_collection, str(repository_id)) == 0


async def test_a_failed_sync_keeps_the_previous_index(harness: Harness) -> None:
    repository_id = await harness.register()
    await harness.index(repository_id)
    before = await harness.points(await harness.repository(repository_id))

    harness.source.fail_with = GitOperationError("git fetch failed: network unreachable")
    job = await harness.index(repository_id)
    assert job.status == JobStatus.FAILED and job.error_code == "git_error"
    assert job.stats["failed_stage"] == "checkout" and job.finished_at is not None
    repository = await harness.repository(repository_id)
    assert repository.status == RepositoryStatus.READY and "network unreachable" in repository.last_error
    assert await harness.points(repository) == before


async def test_a_run_that_lost_its_lease_writes_nothing(harness: Harness) -> None:
    repository_id = await harness.register()
    job_id = await harness.queue(repository_id)

    @asynccontextmanager
    async def taken_over(repository: Repository):  # another worker claims the job mid-run
        async with harness.sessions() as session, session.begin():
            await session.execute(update(IngestionJob).where(IngestionJob.id == job_id).values(run_token=uuid.uuid4()))
        async with harness.source.snapshot(repository) as snapshot:
            yield snapshot

    class TakenOver:
        snapshot = staticmethod(taken_over)

    assert await harness.pipeline(source=TakenOver()).run(job_id) is None
    job = await harness.job(job_id)
    assert job.status == JobStatus.RUNNING  # left to the run that holds the lease
    repository = await harness.repository(repository_id)
    assert repository.commit_sha is None and repository.collection_name is None
    assert await harness.files(repository_id) == {}


async def test_a_job_is_claimed_once_and_an_abandoned_one_can_be_taken_over(harness: Harness) -> None:
    repository_id = await harness.register()
    job_id = await harness.queue(repository_id)
    async with harness.sessions() as session, session.begin():
        token = await crud.claim_job(session, job_id, heartbeat_timeout_s=300)
    async with harness.sessions() as session, session.begin():
        assert token is not None
        assert await crud.claim_job(session, job_id, heartbeat_timeout_s=300) is None
        assert await harness.pipeline().run(job_id) is None  # a second delivery of the task

    async with harness.sessions() as session, session.begin():
        await session.execute(update(IngestionJob).where(IngestionJob.id == job_id)
                              .values(heartbeat_at=func.now() - timedelta(hours=1)))
    async with harness.sessions() as session, session.begin():
        new_token = await crud.claim_job(session, job_id, heartbeat_timeout_s=300)
    assert new_token is not None and new_token != token
    async with harness.sessions() as session, session.begin():
        assert not await crud.touch_job(session, job_id, token)
        assert await crud.touch_job(session, job_id, new_token)


async def test_one_active_job_per_repository(harness: Harness) -> None:
    repository_id = await harness.register()
    async with harness.sessions() as session, session.begin():
        repository = await crud.get_repository(session, repository_id)
        job, created = await request_indexing(session, repository, heartbeat_timeout_s=300)
        again, created_again = await request_indexing(session, repository, full=True, heartbeat_timeout_s=300)
    assert created and not created_again and again.id == job.id and again.kind == JobKind.FULL_REINDEX

    async with harness.sessions() as session, session.begin():
        await crud.claim_job(session, job.id, heartbeat_timeout_s=300)
    async with harness.sessions() as session, session.begin():
        repository = await crud.get_repository(session, repository_id)
        with pytest.raises(ConflictError):
            await request_indexing(session, repository, heartbeat_timeout_s=300)
        with pytest.raises(ConflictError):  # enforced by the database, too
            await crud.create_job(session, repository, JobKind.INCREMENTAL)

    async with harness.sessions() as session, session.begin():  # the worker died
        await session.execute(update(IngestionJob).where(IngestionJob.id == job.id)
                              .values(heartbeat_at=func.now() - timedelta(hours=1)))
    async with harness.sessions() as session, session.begin():
        repository = await crud.get_repository(session, repository_id)
        replacement, created = await request_indexing(session, repository, heartbeat_timeout_s=300)
    assert created and replacement.id != job.id
    abandoned = await harness.job(job.id)
    assert abandoned.status == JobStatus.FAILED and abandoned.error_code == "job_abandoned"
