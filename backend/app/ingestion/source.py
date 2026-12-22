"""Where an indexing run reads a repository from.

``GitHubSource`` refreshes the repository's GitHub metadata, re-applies the access rules
(visibility, size, owner lists) and checks out the repository's ref. Tests use a source
that serves a local directory instead.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, cast

from app.core.config import GitHubSettings, IngestionSettings
from app.database.models import Repository
from app.ingestion.git_workspace import CommitInfo, GitRunner, TrackedFile, checkout
from app.ingestion.github_client import (
    GitHubClient,
    RefType,
    RepositoryMetadata,
    check_repository_allowed,
    parse_github_url,
)


@dataclass(frozen=True, slots=True)
class Snapshot:
    root: Path
    commit: CommitInfo
    tracked_files: list[TrackedFile]
    # Fresh GitHub metadata and language byte counts, when the source has them.
    metadata: RepositoryMetadata | None = None
    languages: dict[str, int] = field(default_factory=dict)


class RepositorySource(Protocol):
    def snapshot(self, repository: Repository) -> AbstractAsyncContextManager[Snapshot]:
        """The repository's files at its ref, available until the context exits."""
        ...


class GitHubSource:
    def __init__(self, github: GitHubSettings, ingestion: IngestionSettings) -> None:
        self._github = github
        self._ingestion = ingestion

    @asynccontextmanager
    async def snapshot(self, repository: Repository) -> AsyncIterator[Snapshot]:
        async with GitHubClient(self._github) as client:
            metadata = await client.get_repository(repository.owner, repository.name)
            check_repository_allowed(metadata, self._github)
            languages = await client.get_languages(metadata.owner, metadata.name)
        # A renamed repository reports its new name; validate it like user input.
        clone_url = parse_github_url(f"https://github.com/{metadata.full_name}").clone_url
        runner = GitRunner(self._ingestion.workspace_dir)
        async with checkout(
            runner,
            clone_url,
            ref=repository.branch,
            ref_type=cast(RefType, repository.ref_type),
            timeout_s=self._github.clone_timeout_s,
            max_workspace_mb=self._ingestion.max_workspace_mb,
        ) as workspace:
            yield Snapshot(workspace.root, workspace.commit, workspace.tracked_files, metadata, languages)
