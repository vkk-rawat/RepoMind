"""The real default model (BAAI/bge-small-en-v1.5) through LlamaIndex. Downloads ~130 MB once."""

from __future__ import annotations

import math

import pytest

from app.core.config import EmbeddingSettings
from app.embeddings.embedding_service import EmbeddingBackend, EmbeddingService, create_backend

pytestmark = pytest.mark.slow

HASHING = "def hash_password(password: str) -> str:\n    return bcrypt.hashpw(password.encode(), bcrypt.gensalt())"
STYLES = ".navbar { display: flex; color: #333; padding: 4px 8px; }"


@pytest.fixture(scope="module")
def backend() -> EmbeddingBackend:
    return create_backend(EmbeddingSettings(_env_file=None))


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_bge_small_gives_normalized_384_dimensional_vectors(backend: EmbeddingBackend) -> None:
    service = EmbeddingService(EmbeddingSettings(_env_file=None), backend=backend)
    identity = await service.start()
    assert (identity.provider, identity.model, identity.dimension) == ("huggingface", "BAAI/bge-small-en-v1.5", 384)
    assert service.max_input_tokens == 512
    result = await service.embed_documents([HASHING, STYLES])
    assert all(math.isclose(math.sqrt(cosine(v, v)), 1.0, rel_tol=1e-3) for v in result.vectors)

    query = await service.embed_query("how are user passwords hashed?")
    assert cosine(query, result.vectors[0]) > cosine(query, result.vectors[1]) + 0.1


async def test_documents_get_no_hidden_prefix(backend: EmbeddingBackend) -> None:
    service = EmbeddingService(EmbeddingSettings(_env_file=None), backend=backend)
    [ours] = (await service.embed_documents([HASHING])).vectors
    direct = backend.model._model.encode([HASHING], normalize_embeddings=True)[0]  # type: ignore[attr-defined]
    assert cosine(ours, direct.tolist()) == pytest.approx(1.0, abs=1e-5)


async def test_queries_get_the_bge_instruction(backend: EmbeddingBackend) -> None:
    service = EmbeddingService(EmbeddingSettings(_env_file=None), backend=backend)
    assert service.query_instruction.startswith("Represent this sentence")
    query = await service.embed_query(HASHING)
    [document] = (await service.embed_documents([HASHING])).vectors
    assert cosine(query, document) < 0.99


def test_inputs_are_truncated_with_the_model_tokenizer(backend: EmbeddingBackend) -> None:
    long = "def handler():\n" + "    value = compute_total(alpha_value, beta_value)\n" * 300
    [(text, cut)] = backend.window.fit([long], 512)
    assert cut and long.startswith(text) and len(text) < len(long)
    [(again, cut_again)] = backend.window.fit([text], 512)
    assert again == text and not cut_again  # the cut text fits, with [CLS] and [SEP]
    assert backend.window.fit([text + " more words here"], 512)[0][1]  # and it is close to the limit
    assert backend.window.fit(["short"], 512) == [("short", False)]
