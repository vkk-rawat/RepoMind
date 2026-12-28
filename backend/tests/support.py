"""Test doubles shared by unit and integration tests."""

from __future__ import annotations

import hashlib
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import PrivateAttr

from app.core.config import (
    AppSettings,
    ChunkingSettings,
    DatabaseSettings,
    EmbeddingSettings,
    GitHubSettings,
    IngestionSettings,
    QdrantSettings,
    RedisSettings,
    Settings,
    WorkerSettings,
)
from app.database.models import Repository
from app.embeddings.embedding_service import EmbeddingBackend, TiktokenWindow
from app.ingestion.git_workspace import CommitInfo, TrackedFile
from app.ingestion.source import Snapshot


def isolated_settings(**groups: Any) -> Settings:
    """Settings that never read backend/.env. ``groups`` replace whole groups (``ingestion=...``)."""
    values: dict[str, Any] = {
        "app": AppSettings(_env_file=None),
        "database": DatabaseSettings(_env_file=None),
        "github": GitHubSettings(_env_file=None),
        "ingestion": IngestionSettings(_env_file=None),
        "chunking": ChunkingSettings(_env_file=None),
        "embedding": EmbeddingSettings(_env_file=None),
        "qdrant": QdrantSettings(_env_file=None),
        "redis": RedisSettings(_env_file=None),
        "worker": WorkerSettings(_env_file=None),
    }
    values.update(groups)
    return Settings(_env_file=None, **values)


class HashEmbedding(BaseEmbedding):
    """Deterministic bag-of-words vectors. Records every text it embeds."""

    dimension: int = 16
    _texts: list[str] = PrivateAttr(default_factory=list)

    @classmethod
    def class_name(cls) -> str:
        return "HashEmbedding"

    @property
    def texts(self) -> list[str]:
        return self._texts

    def vector(self, text: str) -> list[float]:
        values = [0.0] * self.dimension
        for word in text.lower().split():
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest()
            values[int.from_bytes(digest, "little") % self.dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values] if norm else [1.0] + [0.0] * (self.dimension - 1)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        self._texts.extend(texts)
        return [self.vector(text) for text in texts]

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._get_text_embeddings(texts)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embeddings([text])[0]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self.vector(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self.vector(query)


def hash_backend(
    model: BaseEmbedding | None = None,
    *,
    model_name: str = "test/hash-embedding",
    max_input_tokens: int = 512,
    local: bool = True,
) -> EmbeddingBackend:
    return EmbeddingBackend(
        provider="huggingface",
        model_name=model_name,
        model=model or HashEmbedding(),
        window=TiktokenWindow(),
        max_input_tokens=max_input_tokens,
        local=local,
    )


class DirectorySource:
    """Serves a local directory as the repository's checkout; the commit SHA hashes its content."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.fail_with: Exception | None = None

    @asynccontextmanager
    async def snapshot(self, repository: Repository) -> AsyncIterator[Snapshot]:
        if self.fail_with is not None:
            raise self.fail_with
        paths = sorted(p for p in self.root.rglob("*") if p.is_file())
        digest = hashlib.sha1()  # noqa: S324 - a fake commit ID, not security
        tracked = []
        for path in paths:
            relative = path.relative_to(self.root).as_posix()
            digest.update(relative.encode("utf-8") + b"\0" + path.read_bytes())
            tracked.append(TrackedFile(path=relative, mode="100644"))
        commit = CommitInfo(sha=digest.hexdigest(), committed_at=datetime.now(UTC), summary="fixture commit")
        yield Snapshot(root=self.root, commit=commit, tracked_files=tracked)
