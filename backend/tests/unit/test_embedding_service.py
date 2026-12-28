from __future__ import annotations

import fakeredis
import pytest
from pydantic import Field
from redis.asyncio import Redis

from app.core.config import EmbeddingSettings
from app.core.exceptions import ConfigurationError, EmbeddingError, InvalidRequestError
from app.embeddings.embedding_service import (
    EmbeddingIdentity,
    EmbeddingService,
    TiktokenWindow,
    default_instructions,
    is_transient_error,
)
from tests.support import HashEmbedding, hash_backend


def settings(**overrides: object) -> EmbeddingSettings:
    values: dict[str, object] = {"model": "test/hash-embedding", "batch_size": 4, "retry_backoff_base_s": 0.0}
    values.update(overrides)
    return EmbeddingSettings(_env_file=None, **values)


@pytest.fixture
def redis() -> Redis:
    return fakeredis.FakeAsyncRedis()


class FlakyEmbedding(HashEmbedding):
    """Fails with the given HTTP statuses before answering."""

    statuses: list[int] = Field(default_factory=list)
    attempts: int = 0

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        self.attempts += 1
        if self.statuses:
            raise ProviderError(self.statuses.pop(0))
        return self._get_text_embeddings(texts)


class ProviderError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


async def test_start_probes_the_dimension() -> None:
    service = EmbeddingService(settings(), backend=hash_backend())
    identity = await service.start()
    assert identity == EmbeddingIdentity("huggingface", "test/hash-embedding", 16)
    assert await service.start() is identity


async def test_configured_dimension_must_match_the_model() -> None:
    service = EmbeddingService(settings(dimension=384), backend=hash_backend())
    with pytest.raises(ConfigurationError, match="16-dimensional"):
        await service.start()


async def test_documents_are_embedded_in_batches_and_duplicates_once() -> None:
    model = HashEmbedding()
    service = EmbeddingService(settings(batch_size=4), backend=hash_backend(model))
    await service.start()
    model.texts.clear()
    texts = [f"text number {i}" for i in range(9)] + ["text number 0"]
    result = await service.embed_documents(texts)
    assert len(result.vectors) == 10
    assert result.vectors[0] == result.vectors[9] == model.vector("text number 0")
    assert sorted(model.texts) == sorted(set(texts))  # 9 distinct texts, embedded once each


async def test_cache_serves_repeated_texts(redis: Redis) -> None:
    model = HashEmbedding()
    service = EmbeddingService(settings(), redis=redis, backend=hash_backend(model))
    first = await service.embed_documents(["alpha beta", "gamma"])
    assert first.cache_hits == 0
    embedded = len(model.texts)
    again = await EmbeddingService(settings(), redis=redis, backend=hash_backend(model)).embed_documents(
        ["gamma", "alpha beta", "new text"]
    )
    assert again.cache_hits == 2
    assert len(model.texts) == embedded + 2  # the dimension probe and "new text"
    assert again.vectors[1] == pytest.approx(first.vectors[0])


async def test_cache_can_be_disabled(redis: Redis) -> None:
    service = EmbeddingService(settings(cache_enabled=False), redis=redis, backend=hash_backend())
    await service.embed_documents(["alpha"])
    assert (await service.embed_documents(["alpha"])).cache_hits == 0
    assert await redis.dbsize() == 0


async def test_cache_failures_do_not_fail_embedding() -> None:
    server = fakeredis.FakeServer()
    server.connected = False  # every command raises ConnectionError
    model = HashEmbedding()
    service = EmbeddingService(settings(), redis=fakeredis.FakeAsyncRedis(server=server), backend=hash_backend(model))
    result = await service.embed_documents(["still works"])
    assert len(result.vectors) == 1 and result.cache_hits == 0
    server.connected = True  # the cache stays paused after a failure, so it isn't retried on every batch
    await service.embed_documents(["second batch"])
    assert await fakeredis.FakeAsyncRedis(server=server).dbsize() == 0


async def test_over_long_inputs_are_truncated_and_flagged() -> None:
    model = HashEmbedding()
    service = EmbeddingService(settings(), backend=hash_backend(model, max_input_tokens=20))
    long_text = "header line\n" + "word " * 200
    result = await service.embed_documents([long_text, "short"])
    assert result.truncated == [True, False]
    sent = model.texts[-2:]
    assert sent[0].startswith("header line") and len(sent[0]) < len(long_text)


def test_tiktoken_window_cuts_at_the_limit() -> None:
    window = TiktokenWindow()
    [(text, cut)] = window.fit(["one two three four five six"], 3)
    assert cut and text == "one two three"


async def test_query_instruction_is_prepended() -> None:
    model = HashEmbedding()
    service = EmbeddingService(settings(query_instruction="query: "), backend=hash_backend(model))
    await service.embed_query("where is login")
    assert model.texts[-1] == "query: where is login"


async def test_empty_query_is_rejected() -> None:
    service = EmbeddingService(settings(), backend=hash_backend())
    with pytest.raises(InvalidRequestError):
        await service.embed_query("   ")


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("BAAI/bge-small-en-v1.5", ("Represent this sentence for searching relevant passages: ", "")),
        ("BAAI/bge-base-en-v1.5", ("Represent this sentence for searching relevant passages: ", "")),
        ("intfloat/e5-base-v2", ("query: ", "passage: ")),
        ("nomic-embed-text:latest", ("search_query: ", "search_document: ")),
        ("sentence-transformers/all-MiniLM-L6-v2", ("", "")),
        ("BAAI/bge-m3", ("", "")),
        ("text-embedding-3-small", ("", "")),
    ],
)
def test_default_instructions(model: str, expected: tuple[str, str]) -> None:
    assert default_instructions(model) == expected


def test_settings_override_default_instructions() -> None:
    service = EmbeddingService(EmbeddingSettings(_env_file=None, query_instruction=""), backend=hash_backend())
    assert service.query_instruction == ""
    assert EmbeddingService(EmbeddingSettings(_env_file=None)).query_instruction.startswith("Represent")


async def test_hosted_providers_retry_transient_errors() -> None:
    model = FlakyEmbedding(statuses=[429, 503])
    service = EmbeddingService(settings(), backend=hash_backend(model, local=False))
    await service.start()
    assert model.attempts == 3


async def test_hosted_providers_do_not_retry_client_errors() -> None:
    model = FlakyEmbedding(statuses=[400])
    service = EmbeddingService(settings(), backend=hash_backend(model, local=False))
    with pytest.raises(EmbeddingError) as raised:
        await service.start()
    assert model.attempts == 1
    assert raised.value.details["transient"] is False


async def test_retries_are_bounded() -> None:
    model = FlakyEmbedding(statuses=[500] * 10)
    service = EmbeddingService(settings(max_attempts=3), backend=hash_backend(model, local=False))
    with pytest.raises(EmbeddingError) as raised:
        await service.start()
    assert model.attempts == 3
    assert raised.value.details["transient"] is True


async def test_vectors_of_the_wrong_dimension_are_rejected() -> None:
    model = HashEmbedding()
    service = EmbeddingService(settings(), backend=hash_backend(model))
    await service.start()
    model.dimension = 8
    with pytest.raises(EmbeddingError, match="dimension"):
        await service.embed_documents(["changed size"])


def test_transient_error_classification() -> None:
    assert is_transient_error(ProviderError(429))
    assert is_transient_error(ProviderError(502))
    assert not is_transient_error(ProviderError(401))
    assert is_transient_error(TimeoutError())
    assert not is_transient_error(ValueError("bad input"))
