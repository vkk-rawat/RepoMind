from __future__ import annotations

import os

import pytest

from app.core.config import GitHubSettings, IngestionSettings

# Settings prefixes read by the application. Tests must not pick up the developer's values.
_APP_ENV_PREFIXES = (
    "APP_", "DATABASE_", "GITHUB_", "INGEST_", "CHUNK_", "EMBEDDING_", "QDRANT_", "REDIS_", "WORKER_",
)


@pytest.fixture(autouse=True)
def _isolated_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.upper().startswith(_APP_ENV_PREFIXES):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture
def ingestion_settings(tmp_path) -> IngestionSettings:
    # _env_file=None: tests never read the developer's backend/.env.
    return IngestionSettings(_env_file=None, workspace_dir=tmp_path / "workspaces")


@pytest.fixture
def github_settings() -> GitHubSettings:
    return GitHubSettings(_env_file=None, token=None, retry_backoff_base_s=0.0, max_attempts=3)
