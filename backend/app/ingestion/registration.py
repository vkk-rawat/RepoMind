"""From a repository URL to a registered repository with a queued indexing job.

Shared by the CLI and the API. The caller commits the session and only then dispatches the
job to the worker, so the worker always finds the job row.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.exceptions import ConflictError
from app.database import crud
from app.database.models import IngestionJob, JobKind, JobStatus, Repository
from app.ingestion.git_workspace import GitRunner, ls_remote
from app.ingestion.github_client import (
    GitHubClient,
    RefType,
    RepositoryMetadata,
    check_repository_allowed,
    normalize_subdirectory,
    parse_github_url,
    resolve_ref,
)


@dataclass(frozen=True, slots=True)
class RepositoryTarget:
    """A validated repository, ref and subdirectory, ready to register."""

    metadata: RepositoryMetadata
    ref: str
    ref_type: RefType
    commit_sha: str | None  # the ref's current commit, from ls-remote
    subdirectory: str
    branches: list[str]  # all branches, default first

    @property
    def url(self) -> str:
        base = f"https://github.com/{self.metadata.full_name}"
        if self.ref == self.metadata.default_branch and not self.subdirectory:
            return base
        return "/".join(part for part in (base, "tree", self.ref, self.subdirectory) if part)


async def resolve_target(
    url: str, settings: Settings, *, branch: str | None = None, subdirectory: str | None = None
) -> RepositoryTarget:
    """Validate the URL, check the repository against the access rules, resolve the ref.

    ``branch`` (a branch, tag or commit SHA) and ``subdirectory`` override the URL's.
    """
    parsed = parse_github_url(url)
    async with GitHubClient(settings.github) as github:
        metadata = await github.get_repository(parsed.owner, parsed.repo)
    check_repository_allowed(metadata, settings.github)
    canonical = parse_github_url(f"https://github.com/{metadata.full_name}")
    refs = await ls_remote(GitRunner(settings.ingestion.workspace_dir), canonical.clone_url)
    resolved = resolve_ref((branch,) if branch else parsed.tree_path, refs, metadata.default_branch)
    branches = sorted(refs.branches, key=lambda name: (name != metadata.default_branch, name))
    return RepositoryTarget(
        metadata=metadata,
        ref=resolved.ref,
        ref_type=resolved.ref_type,
        commit_sha=resolved.commit_sha,
        subdirectory=normalize_subdirectory(subdirectory) if subdirectory else resolved.subdirectory,
        branches=branches,
    )


async def register_repository(session: AsyncSession, target: RepositoryTarget) -> tuple[Repository, bool]:
    """The repository row for ``target``, created if needed. Returns (repository, created)."""
    metadata = target.metadata
    key = {"owner": metadata.owner, "name": metadata.name, "branch": target.ref, "subdirectory": target.subdirectory}
    existing = await crud.find_repository(session, **key)
    if existing is not None:
        return existing, False
    repository = Repository(
        **key,
        ref_type=target.ref_type,
        url=target.url,
        default_branch=metadata.default_branch,
        description=metadata.description,
        visibility=metadata.visibility,
        size_kb=metadata.size_kb,
        github_metadata=github_metadata(metadata),
    )
    try:
        async with session.begin_nested():
            session.add(repository)
    except IntegrityError:  # registered concurrently
        existing = await crud.find_repository(session, **key)
        if existing is None:
            raise
        return existing, False
    return repository, True


def github_metadata(metadata: RepositoryMetadata) -> dict[str, object]:
    return {
        "full_name": metadata.full_name,
        "html_url": metadata.html_url,
        "stars": metadata.stars,
        "topics": list(metadata.topics),
        "license": metadata.license,
        "archived": metadata.archived,
        "fork": metadata.fork,
        "pushed_at": metadata.pushed_at.isoformat() if metadata.pushed_at else None,
    }


async def request_indexing(
    session: AsyncSession,
    repository: Repository,
    *,
    full: bool = False,
    request_id: str | None = None,
    heartbeat_timeout_s: int,
) -> tuple[IngestionJob, bool]:
    """Queue a job for the repository. Returns (job, created).

    A job that is still queued is returned instead of a second one (upgraded to a full
    reindex if one is asked for); dispatching it again is harmless. A running job is a
    conflict.
    """
    await crud.fail_abandoned_jobs(session, repository.id, heartbeat_timeout_s=heartbeat_timeout_s)
    existing = await crud.active_job(session, repository.id)
    if existing is not None:
        if existing.status == JobStatus.QUEUED:
            if full:
                existing.kind = JobKind.FULL_REINDEX
            return existing, False
        raise ConflictError(
            "An indexing job is already running for this repository.", details={"job_id": str(existing.id)}
        )
    if full:
        kind = JobKind.FULL_REINDEX
    else:
        kind = JobKind.INITIAL if repository.last_indexed_at is None else JobKind.INCREMENTAL
    return await crud.create_job(session, repository, kind, request_id=request_id), True
