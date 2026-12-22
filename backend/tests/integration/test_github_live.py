"""Live checks against github.com over the git protocol (no REST API quota is used).

Run with ``uv run pytest -m network``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import IngestionSettings
from app.core.exceptions import NotFoundError
from app.ingestion.git_workspace import GitRunner, checkout, ls_remote
from app.ingestion.github_client import parse_github_url, resolve_ref
from app.ingestion.gitingest_service import GitIngestService

pytestmark = pytest.mark.network

SPOON_KNIFE = "https://github.com/octocat/Spoon-Knife"


async def test_checkout_and_digest_a_public_repository(tmp_path: Path, ingestion_settings: IngestionSettings) -> None:
    url = parse_github_url(SPOON_KNIFE)
    runner = GitRunner(tmp_path / "ws")
    refs = await ls_remote(runner, url.clone_url)
    resolved = resolve_ref((), refs, "main" if "main" in refs.branches else "master")

    async with checkout(
        runner, url.clone_url, ref=resolved.ref, ref_type=resolved.ref_type, timeout_s=120, max_workspace_mb=50
    ) as workspace:
        assert workspace.commit.sha == resolved.commit_sha
        digest = await GitIngestService(ingestion_settings).digest(
            workspace.root, workspace.tracked_files, owner=url.owner, repo=url.repo,
            ref=resolved.ref, commit_sha=workspace.commit.sha,
        )
        root = workspace.root

    assert not root.exists(), "the checkout must be removed on exit"
    assert {"README.md", "index.html", "styles.css"} <= {f.path for f in digest.files}
    assert "Spoon-Knife" in digest.summary or "spoon-knife" in digest.summary.lower()


async def test_checkout_by_commit_sha(tmp_path: Path) -> None:
    url = parse_github_url(SPOON_KNIFE)
    runner = GitRunner(tmp_path / "ws")
    refs = await ls_remote(runner, url.clone_url)
    sha = next(iter(refs.branches.values()))
    resolved = resolve_ref((sha,), refs, "main")
    async with checkout(
        runner, url.clone_url, ref=resolved.ref, ref_type="commit", timeout_s=120, max_workspace_mb=50
    ) as workspace:
        assert workspace.commit.sha == sha


async def test_missing_repository_and_ref(tmp_path: Path) -> None:
    runner = GitRunner(tmp_path / "ws")
    with pytest.raises(NotFoundError) as excinfo:
        await ls_remote(runner, "https://github.com/octocat/this-repository-does-not-exist-9f3a.git")
    assert excinfo.value.code == "repository_not_found"

    url = parse_github_url(SPOON_KNIFE)
    with pytest.raises(NotFoundError) as excinfo:
        async with checkout(
            runner, url.clone_url, ref="no-such-branch-9f3a", ref_type="branch", timeout_s=120, max_workspace_mb=50
        ):
            pass
    assert excinfo.value.code == "ref_not_found"
