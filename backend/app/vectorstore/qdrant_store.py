"""Qdrant index: one collection per embedding model, shared by all repositories.

- **Collections** are named ``<prefix>__<provider>__<model>__<dimension>``. Each point has two
  named vectors: ``dense`` (cosine) and ``bm25`` (sparse, with Qdrant's IDF modifier, so a
  sparse search scores BM25). The collection metadata records the embedding provider,
  model, dimension, sparse encoder and payload schema, and ``ensure_collection`` refuses a
  collection whose metadata or vector layout doesn't match.
- **Tenancy.** ``repository_id`` is a tenant payload index and the HNSW graph is built per
  tenant (``payload_m``, no global graph), the layout Qdrant recommends for many isolated
  tenants. Every read and delete filters on it.
- **Payload indexes** cover the fields retrieval filters on.
- **Writes** are batched upserts of deterministic point IDs, so re-indexing a chunk
  overwrites it instead of duplicating it, and deletes by ID or by repository. Transient
  failures (connection errors, 5xx, 429) are retried with backoff.
"""

from __future__ import annotations

import random
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception, stop_after_attempt

from app.core.config import QdrantSettings
from app.core.exceptions import IndexMismatchError, VectorStoreError
from app.core.logging import get_logger
from app.embeddings.embedding_service import EmbeddingIdentity
from app.vectorstore.sparse import SPARSE_ENCODER, SparseVector

logger = get_logger(__name__)

T = TypeVar("T")

# Version of the point payload layout (app/ingestion/metadata.py plus text fields).
SCHEMA_VERSION = 1
DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"

_PROVIDER_SLUGS = {"huggingface": "hf", "openai_compatible": "openai", "ollama": "ollama"}
_TENANT_FIELD = "repository_id"
_KEYWORD_FIELDS = (
    "branch", "file_path", "dir_prefixes", "programming_language", "file_extension", "chunk_type",
    "symbol_name", "symbols", "file_category", "file_tags",
)
_INTEGER_FIELDS = ("chunk_index",)
_SCROLL_PAGE = 1000
_DELETE_BATCH = 1000
_PATHS_PER_FILTER = 256
_ATTEMPTS = 4


def collection_name(prefix: str, identity: EmbeddingIdentity) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", identity.model.lower()).strip("-")[:80]
    return f"{prefix}__{_PROVIDER_SLUGS.get(identity.provider, identity.provider)}__{slug}__{identity.dimension}"


def collection_metadata(identity: EmbeddingIdentity) -> dict[str, Any]:
    return {
        "embedding_provider": identity.provider,
        "embedding_model": identity.model,
        "embedding_dimension": identity.dimension,
        "sparse_encoder": SPARSE_ENCODER,
        "schema_version": SCHEMA_VERSION,
    }


@dataclass(frozen=True, slots=True)
class IndexPoint:
    id: str  # chunk ID (UUID)
    dense: list[float]
    sparse: SparseVector
    payload: dict[str, Any]


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, ResponseHandlingException):  # connection refused, timeouts
        return True
    return isinstance(exc, UnexpectedResponse) and (exc.status_code == 429 or exc.status_code >= 500)


def _wait(state: RetryCallState) -> float:
    return min(8.0, 0.5 * 2 ** (state.attempt_number - 1)) + random.uniform(0, 0.25)  # noqa: S311


class QdrantStore:
    def __init__(self, client: AsyncQdrantClient, settings: QdrantSettings) -> None:
        self._client = client
        self._settings = settings

    @classmethod
    def connect(cls, settings: QdrantSettings) -> QdrantStore:
        api_key = settings.api_key.get_secret_value() if settings.api_key else None
        return cls(AsyncQdrantClient(url=settings.url, api_key=api_key, timeout=settings.timeout_s), settings)

    @property
    def client(self) -> AsyncQdrantClient:
        return self._client

    def collection_for(self, identity: EmbeddingIdentity) -> str:
        return collection_name(self._settings.collection_prefix, identity)

    async def close(self) -> None:
        await self._client.close()

    async def _call(self, operation: str, func: Callable[[], Awaitable[T]]) -> T:
        retrying = AsyncRetrying(
            stop=stop_after_attempt(_ATTEMPTS), wait=_wait, retry=retry_if_exception(_is_transient), reraise=True
        )

        async def attempt() -> T:  # tenacity calls plain callables without awaiting their result
            return await func()

        try:
            return await retrying(attempt)
        except (ResponseHandlingException, UnexpectedResponse) as exc:
            raise VectorStoreError(
                f"Qdrant {operation} failed: {str(exc)[:300]}", details={"operation": operation}
            ) from exc

    # --- collections -------------------------------------------------------------------
    async def ensure_collection(self, identity: EmbeddingIdentity) -> str:
        """Create the collection for ``identity`` or check the existing one. Returns its name."""
        name = self.collection_for(identity)
        expected = collection_metadata(identity)
        if not await self._call("collection_exists", lambda: self._client.collection_exists(name)):
            try:
                await self._client.create_collection(
                    name,
                    vectors_config={
                        DENSE_VECTOR: models.VectorParams(
                            size=identity.dimension, distance=models.Distance.COSINE, on_disk=self._settings.on_disk
                        )
                    },
                    sparse_vectors_config={SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)},
                    hnsw_config=models.HnswConfigDiff(m=0, payload_m=16),
                    metadata=expected,
                )
                logger.info("qdrant_collection_created", collection=name, **expected)
            except UnexpectedResponse as exc:
                if exc.status_code != 409:  # 409: created concurrently by another worker
                    raise VectorStoreError(f"Could not create Qdrant collection {name}: {str(exc)[:300]}") from exc
            except ResponseHandlingException as exc:
                raise VectorStoreError(f"Could not create Qdrant collection {name}: {str(exc)[:300]}") from exc

        info = await self._call("get_collection", lambda: self._client.get_collection(name))
        self._check_layout(name, info, identity, expected)
        await self._ensure_payload_indexes(name, info.payload_schema or {})
        return name

    @staticmethod
    def _check_layout(
        name: str, info: models.CollectionInfo, identity: EmbeddingIdentity, expected: dict[str, Any]
    ) -> None:
        actual = info.config.metadata or {}
        problems = {key: {"expected": value, "found": actual.get(key)}
                    for key, value in expected.items() if actual.get(key) != value}
        vectors = info.config.params.vectors
        dense = vectors.get(DENSE_VECTOR) if isinstance(vectors, dict) else None
        if dense is None or dense.size != identity.dimension or dense.distance != models.Distance.COSINE:
            problems["dense_vector"] = {"expected": f"{identity.dimension}-d cosine", "found": str(dense)}
        sparse = (info.config.params.sparse_vectors or {}).get(SPARSE_VECTOR)
        if sparse is None or sparse.modifier != models.Modifier.IDF:
            problems["sparse_vector"] = {"expected": "bm25 with IDF", "found": str(sparse)}
        if problems:
            raise IndexMismatchError(
                f"Qdrant collection '{name}' was created for a different embedding model, sparse encoder "
                "or payload schema. Delete it and reindex the repositories that used it.",
                details={"collection": name, "mismatches": problems},
            )

    async def _ensure_payload_indexes(self, name: str, existing: dict[str, Any]) -> None:
        wanted: dict[str, Any] = {
            _TENANT_FIELD: models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
            **{field: models.PayloadSchemaType.KEYWORD for field in _KEYWORD_FIELDS},
            **{field: models.PayloadSchemaType.INTEGER for field in _INTEGER_FIELDS},
        }
        missing = [(field, schema) for field, schema in wanted.items() if field not in existing]
        for position, (field, schema) in enumerate(missing):
            # Each acknowledged index creation takes ~0.7 s. Qdrant applies a collection's
            # updates in order, so waiting for the last one waits for them all.
            wait = position == len(missing) - 1
            await self._call(
                "create_payload_index",
                lambda field=field, schema=schema, wait=wait: self._client.create_payload_index(
                    name, field_name=field, field_schema=schema, wait=wait
                ),
            )

    async def collection_exists(self, name: str) -> bool:
        return await self._call("collection_exists", lambda: self._client.collection_exists(name))

    async def delete_collection(self, name: str) -> None:
        await self._call("delete_collection", lambda: self._client.delete_collection(name))

    # --- points ------------------------------------------------------------------------
    async def upsert(self, collection: str, points: Sequence[IndexPoint]) -> None:
        size = self._settings.upsert_batch_size
        for start in range(0, len(points), size):
            structs = [
                models.PointStruct(
                    id=point.id,
                    vector={
                        DENSE_VECTOR: point.dense,
                        SPARSE_VECTOR: models.SparseVector(indices=point.sparse.indices, values=point.sparse.values),
                    },
                    payload=point.payload,
                )
                for point in points[start:start + size]
            ]
            await self._call(
                "upsert", lambda structs=structs: self._client.upsert(collection, points=structs, wait=True)
            )

    async def point_ids(
        self, collection: str, repository_id: str, file_paths: Sequence[str] | None = None
    ) -> set[str]:
        """IDs of a repository's points, optionally only those of ``file_paths``."""
        if file_paths is not None and not file_paths:
            return set()
        groups: list[Sequence[str] | None] = (
            [None] if file_paths is None
            else [file_paths[i:i + _PATHS_PER_FILTER] for i in range(0, len(file_paths), _PATHS_PER_FILTER)]
        )
        ids: set[str] = set()
        for group in groups:
            scroll_filter = repository_filter(repository_id, file_paths=group)
            offset: Any = None
            while True:
                points, offset = await self._call(
                    "scroll",
                    lambda offset=offset, scroll_filter=scroll_filter: self._client.scroll(
                        collection, scroll_filter=scroll_filter, limit=_SCROLL_PAGE, offset=offset,
                        with_payload=False, with_vectors=False,
                    ),
                )
                ids.update(str(point.id) for point in points)
                if offset is None:
                    break
        return ids

    async def delete_points(self, collection: str, ids: Sequence[str]) -> None:
        for start in range(0, len(ids), _DELETE_BATCH):
            selector = models.PointIdsList(points=list(ids[start:start + _DELETE_BATCH]))
            await self._call(
                "delete", lambda selector=selector: self._client.delete(collection, points_selector=selector, wait=True)
            )

    async def delete_repository(self, collection: str, repository_id: str) -> None:
        """Remove every point of a repository. A missing collection is not an error."""
        if not await self.collection_exists(collection):
            return
        selector = models.FilterSelector(filter=repository_filter(repository_id))
        await self._call("delete", lambda: self._client.delete(collection, points_selector=selector, wait=True))

    async def count(self, collection: str, repository_id: str) -> int:
        result = await self._call(
            "count",
            lambda: self._client.count(collection, count_filter=repository_filter(repository_id), exact=True),
        )
        return result.count


def repository_filter(repository_id: str, *, file_paths: Sequence[str] | None = None) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(key=_TENANT_FIELD, match=models.MatchValue(value=repository_id))
    ]
    if file_paths is not None:
        must.append(models.FieldCondition(key="file_path", match=models.MatchAny(any=list(file_paths))))
    return models.Filter(must=must)
