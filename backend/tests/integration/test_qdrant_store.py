"""QdrantStore against Qdrant's in-process mode and the real server (each test runs on both)."""

from __future__ import annotations

import uuid

import pytest
from qdrant_client import models

from app.core.exceptions import IndexMismatchError
from app.embeddings.embedding_service import EmbeddingIdentity
from app.vectorstore.qdrant_store import (
    DENSE_VECTOR,
    SPARSE_VECTOR,
    IndexPoint,
    QdrantStore,
    collection_metadata,
    repository_filter,
)
from app.vectorstore.sparse import encode_document, encode_query

pytestmark = pytest.mark.integration

IDENTITY = EmbeddingIdentity("huggingface", "BAAI/bge-small-en-v1.5", 4)


def point(repository_id: str, path: str, text: str, dense: list[float] | None = None) -> IndexPoint:
    return IndexPoint(
        id=str(uuid.uuid4()),
        dense=dense or [1.0, 0.0, 0.0, 0.0],
        sparse=encode_document(text),
        payload={"repository_id": repository_id, "file_path": path, "text": text},
    )


async def test_collection_is_created_once_with_its_embedding_metadata(qdrant_store: QdrantStore) -> None:
    name = await qdrant_store.ensure_collection(IDENTITY)
    assert name == qdrant_store.collection_for(IDENTITY)
    assert name.endswith("__hf__baai-bge-small-en-v1-5__4")
    assert await qdrant_store.ensure_collection(IDENTITY) == name
    info = await qdrant_store.client.get_collection(name)
    assert info.config.metadata == collection_metadata(IDENTITY)


async def test_collection_with_other_metadata_is_rejected(qdrant_store: QdrantStore) -> None:
    identity = EmbeddingIdentity("huggingface", f"mismatch-{uuid.uuid4().hex[:8]}", 4)
    name = qdrant_store.collection_for(identity)
    await qdrant_store.client.create_collection(
        name,
        vectors_config={DENSE_VECTOR: models.VectorParams(size=4, distance=models.Distance.COSINE)},
        sparse_vectors_config={SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        metadata={**collection_metadata(identity), "sparse_encoder": "bm25-code-v0"},
    )
    with pytest.raises(IndexMismatchError) as raised:
        await qdrant_store.ensure_collection(identity)
    assert raised.value.code == "reindex_required"
    assert set(raised.value.details["mismatches"]) == {"sparse_encoder"}


async def test_upserts_are_idempotent_and_deletes_are_scoped(qdrant_store: QdrantStore) -> None:
    name = await qdrant_store.ensure_collection(IDENTITY)
    repo_a, repo_b = str(uuid.uuid4()), str(uuid.uuid4())
    points = [point(repo_a, f"src/{i % 3}.py", f"def handler_{i}(): pass") for i in range(7)]
    await qdrant_store.upsert(name, points)
    await qdrant_store.upsert(name, points)
    await qdrant_store.upsert(name, [point(repo_b, "src/0.py", "other repository")])
    assert await qdrant_store.count(name, repo_a) == 7
    assert await qdrant_store.count(name, repo_b) == 1

    in_file = await qdrant_store.point_ids(name, repo_a, ["src/0.py"])
    assert in_file == {p.id for p in points if p.payload["file_path"] == "src/0.py"}
    assert await qdrant_store.point_ids(name, repo_a, []) == set()

    await qdrant_store.delete_points(name, sorted(in_file))
    assert await qdrant_store.count(name, repo_a) == 7 - len(in_file)
    await qdrant_store.delete_repository(name, repo_a)
    assert await qdrant_store.count(name, repo_a) == 0
    assert await qdrant_store.count(name, repo_b) == 1
    await qdrant_store.delete_repository("missing-collection", repo_b)  # not an error


async def test_point_ids_pages_through_large_repositories(qdrant_store: QdrantStore) -> None:
    name = await qdrant_store.ensure_collection(IDENTITY)
    repository_id = str(uuid.uuid4())
    points = [point(repository_id, f"f{i}.py", f"x{i}") for i in range(2600)]
    await qdrant_store.upsert(name, points)
    assert await qdrant_store.point_ids(name, repository_id) == {p.id for p in points}
    paths = [f"f{i}.py" for i in range(300)]  # more paths than one filter carries
    assert len(await qdrant_store.point_ids(name, repository_id, paths)) == 300


async def test_sparse_vectors_score_exact_identifiers_with_idf(qdrant_store: QdrantStore) -> None:
    name = await qdrant_store.ensure_collection(IDENTITY)
    repository_id = str(uuid.uuid4())
    texts = {
        "auth.py": "def authenticate_user(name, password): return check(name, password)",
        "users.py": "def get_user(user_id): return session.get(User, user_id)",
        "items.py": "def get_item(item_id): return session.get(Item, item_id)",
        "util.py": "def get_config(): return load()",
    }
    await qdrant_store.upsert(name, [point(repository_id, path, text) for path, text in texts.items()])
    query = encode_query("where is get_user defined")
    result = await qdrant_store.client.query_points(
        name,
        query=models.SparseVector(indices=query.indices, values=query.values),
        using=SPARSE_VECTOR,
        query_filter=repository_filter(repository_id),
        with_payload=True,
        limit=4,
    )
    assert result.points[0].payload["file_path"] == "users.py"


async def test_dense_search_is_isolated_by_repository(qdrant_store: QdrantStore) -> None:
    name = await qdrant_store.ensure_collection(IDENTITY)
    mine, theirs = str(uuid.uuid4()), str(uuid.uuid4())
    await qdrant_store.upsert(name, [
        point(mine, "a.py", "mine", dense=[0.0, 1.0, 0.0, 0.0]),
        point(theirs, "b.py", "theirs", dense=[1.0, 0.0, 0.0, 0.0]),
    ])
    result = await qdrant_store.client.query_points(
        name, query=[1.0, 0.0, 0.0, 0.0], using=DENSE_VECTOR, query_filter=repository_filter(mine),
        with_payload=True, limit=5,
    )
    assert [p.payload["file_path"] for p in result.points] == ["a.py"]
