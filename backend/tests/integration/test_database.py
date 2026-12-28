from __future__ import annotations

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import IndexedFile, IngestionJob, JobKind, JobStatus, Repository, RepositoryStatus

pytestmark = pytest.mark.integration


def _repository(**overrides: object) -> Repository:
    values: dict[str, object] = {
        "owner": "fastapi", "name": "full-stack-fastapi-template", "branch": "master",
        "url": "https://github.com/fastapi/full-stack-fastapi-template",
    }
    values.update(overrides)
    return Repository(**values)


async def test_repository_defaults_and_json_round_trip(db_session: AsyncSession) -> None:
    repo = _repository(stats={"skipped": {"excluded": 18, "symlink": 4}}, languages={"Python": 1200})
    db_session.add(repo)
    await db_session.commit()
    db_session.expunge_all()

    loaded = await db_session.get(Repository, repo.id)
    assert loaded is not None
    assert loaded.status == RepositoryStatus.PENDING
    assert loaded.subdirectory == ""
    assert loaded.ref_type == "branch"
    assert loaded.stats == {"skipped": {"excluded": 18, "symlink": 4}}
    assert loaded.languages == {"Python": 1200}
    assert loaded.created_at is not None and loaded.created_at.tzinfo is not None


async def test_same_source_cannot_be_registered_twice(db_session: AsyncSession) -> None:
    db_session.add(_repository())
    await db_session.commit()
    db_session.add(_repository())
    with pytest.raises(IntegrityError, match="uq_repository_source"):
        await db_session.commit()
    await db_session.rollback()

    # A different subdirectory or branch of the same repository is a separate source.
    db_session.add_all([_repository(subdirectory="backend"), _repository(branch="dev")])
    await db_session.commit()
    assert await db_session.scalar(select(func.count()).select_from(Repository)) == 3


async def test_deleting_a_repository_cascades(db_session: AsyncSession) -> None:
    repo = _repository()
    db_session.add(repo)
    await db_session.flush()
    db_session.add_all(
        [
            IngestionJob(repository_id=repo.id, kind=JobKind.INITIAL),
            IndexedFile(
                repository_id=repo.id, path="backend/app/main.py", language="python", category="source",
                size_bytes=100, line_count=10, content_hash="0" * 64,
            ),
        ]
    )
    await db_session.commit()
    job = await db_session.scalar(select(IngestionJob))
    assert job is not None and job.status == JobStatus.QUEUED and job.stage == "queued"

    await db_session.delete(repo)
    await db_session.commit()
    assert await db_session.scalar(select(func.count()).select_from(IngestionJob)) == 0
    assert await db_session.scalar(select(func.count()).select_from(IndexedFile)) == 0
