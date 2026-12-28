"""Dense embeddings for chunks and queries.

Providers come from LlamaIndex: ``HuggingFaceEmbedding`` (a local sentence-transformers
model), ``OpenAILikeEmbedding`` (any OpenAI-compatible ``/embeddings`` API) and
``OllamaEmbedding``. Around them this service adds what indexing needs:

- **Token-length validation.** Inputs are measured with the model's own tokenizer (Hugging
  Face) or tiktoken cl100k (hosted providers). An input over the limit is cut at a token
  boundary, so it keeps its header and leading text, and is flagged as truncated.
- **Batching**, with ``EMBEDDING_CONCURRENCY`` batches in flight. Local models run in a
  worker thread, so the event loop stays responsive.
- **Retries** with exponential backoff and jitter for transient provider errors (rate
  limits, 5xx, timeouts, dropped connections), honouring ``Retry-After``. Other errors fail
  at once.
- **A Redis cache** keyed by model identity and exact input text, so re-embedding unchanged
  text costs nothing. Cache failures are logged and ignored.
- **One dimension**, probed at start, checked against ``EMBEDDING_DIMENSION`` and enforced on
  every returned vector.

Queries and documents go through the same text path. The service adds the query and
document prefixes itself, so it controls every prefix and counts it against the limit.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import numpy as np
import openai
import tiktoken
from llama_index.core.base.embeddings.base import BaseEmbedding
from redis.asyncio import Redis
from redis.exceptions import RedisError
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception, stop_after_attempt

from app.core.config import EmbeddingSettings
from app.core.exceptions import ConfigurationError, EmbeddingError, InvalidRequestError
from app.core.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_MAX_INPUT_TOKENS = {"openai_compatible": 8191, "ollama": 2048}
_CACHE_PREFIX = "repomind:emb:v1"
_MAX_BACKOFF_S = 30.0
_MAX_RETRY_AFTER_S = 60.0
# After a cache error, the cache is skipped for this long instead of failing every batch.
_CACHE_PAUSE_S = 60.0

_BGE_QUERY = "Represent this sentence for searching relevant passages: "
# (pattern on the lowercased model name, query prefix, document prefix), from the model cards.
_KNOWN_INSTRUCTIONS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"(^|/)bge-(small|base|large)-en(-v1\.5)?$"), _BGE_QUERY, ""),
    (re.compile(r"(^|/)mxbai-embed-large"), _BGE_QUERY, ""),
    (re.compile(r"(^|/)(multilingual-)?e5-(small|base|large)(-v2)?$"), "query: ", "passage: "),
    (re.compile(r"(^|/)nomic-embed-text"), "search_query: ", "search_document: "),
)


def default_instructions(model: str) -> tuple[str, str]:
    """The (query, document) prefixes a model was trained with, or empty strings."""
    name = model.lower()
    for pattern, query, document in _KNOWN_INSTRUCTIONS:
        if pattern.search(name):
            return query, document
    return "", ""


# --- token windows -----------------------------------------------------------------------

class TokenWindow(Protocol):
    def fit(self, texts: Sequence[str], limit: int) -> list[tuple[str, bool]]:
        """Each text cut to at most ``limit`` tokens, and whether it was cut."""
        ...


class TiktokenWindow:
    """Counts with tiktoken cl100k_base: exact for OpenAI's embedding models, an estimate otherwise."""

    def __init__(self, encoding: str = "cl100k_base") -> None:
        self._encoding = tiktoken.get_encoding(encoding)

    def fit(self, texts: Sequence[str], limit: int) -> list[tuple[str, bool]]:
        fitted: list[tuple[str, bool]] = []
        for text, tokens in zip(texts, self._encoding.encode_ordinary_batch(list(texts)), strict=True):
            if len(tokens) <= limit:
                fitted.append((text, False))
            else:
                fitted.append((self._encoding.decode_bytes(tokens[:limit]).decode("utf-8", errors="ignore"), True))
        return fitted


class HuggingFaceWindow:
    """Counts with the model's own fast tokenizer, special tokens included."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoTokenizer  # heavy import, only needed for local models

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ConfigurationError(f"Embedding model '{model_name}' has no fast tokenizer to count tokens with.")
        # A private instance: sentence-transformers reconfigures truncation on its own one per call.
        backend.no_truncation()
        backend.no_padding()
        self._backend = backend

    def fit(self, texts: Sequence[str], limit: int) -> list[tuple[str, bool]]:
        encodings = self._backend.encode_batch(list(texts))
        return [self._fit_one(text, encoding, limit) for text, encoding in zip(texts, encodings, strict=True)]

    def _fit_one(self, text: str, encoding: Any, limit: int) -> tuple[str, bool]:
        if len(encoding.ids) <= limit:
            return text, False
        for _ in range(4):
            ends = [end for (_start, end), special in zip(encoding.offsets, encoding.special_tokens_mask, strict=True)
                    if not special]
            specials = len(encoding.ids) - len(ends)
            keep = max(1, min(len(ends), limit - specials))
            text = text[: ends[keep - 1]]
            encoding = self._backend.encode(text)
            if len(encoding.ids) <= limit:
                break
        return text, True


# --- providers -----------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class EmbeddingBackend:
    provider: str
    model_name: str
    model: BaseEmbedding
    window: TokenWindow
    max_input_tokens: int
    # In-process model: called from a worker thread and never retried.
    local: bool


_LOCAL_MODELS: dict[tuple[str, str], tuple[BaseEmbedding, HuggingFaceWindow]] = {}
_LOCAL_MODELS_LOCK = threading.Lock()


def create_backend(settings: EmbeddingSettings) -> EmbeddingBackend:
    """Build the configured provider. Blocking: a local model takes seconds to load (longer on
    first download). Local models are loaded once per process and shared."""
    if settings.provider == "huggingface":
        model, window = _local_model(settings)
        model_limit = int(getattr(model, "max_length", 0) or 512)
        limit = min(settings.max_input_tokens or model_limit, model_limit)
        return EmbeddingBackend("huggingface", settings.model, model, window, limit, local=True)

    limit = settings.max_input_tokens or _DEFAULT_MAX_INPUT_TOKENS[settings.provider]
    hosted: BaseEmbedding
    if settings.provider == "openai_compatible":
        from llama_index.embeddings.openai_like import OpenAILikeEmbedding

        if not settings.base_url:
            raise ConfigurationError("EMBEDDING_BASE_URL is required for the openai_compatible provider.")
        hosted = OpenAILikeEmbedding(
            model_name=settings.model,
            api_base=settings.base_url,
            api_key=settings.api_key.get_secret_value() if settings.api_key else "unused",
            dimensions=settings.dimension,
            embed_batch_size=settings.batch_size,
            max_retries=0,  # retried by this service, with backoff
            timeout=settings.request_timeout_s,
        )
    else:
        from llama_index.embeddings.ollama import OllamaEmbedding

        hosted = OllamaEmbedding(
            model_name=settings.model,
            base_url=settings.base_url or "http://127.0.0.1:11434",
            embed_batch_size=settings.batch_size,
            client_kwargs={"timeout": settings.request_timeout_s},
        )
    return EmbeddingBackend(settings.provider, settings.model, hosted, TiktokenWindow(), limit, local=False)


def _local_model(settings: EmbeddingSettings) -> tuple[BaseEmbedding, HuggingFaceWindow]:
    key = (settings.model, settings.device)
    with _LOCAL_MODELS_LOCK:
        cached = _LOCAL_MODELS.get(key)
        if cached is None:
            from huggingface_hub.constants import HF_HUB_CACHE
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding

            logger.info("embedding_model_loading", model=settings.model, device=settings.device)
            # LlamaIndex would store the weights in its own cache directory; the standard Hub
            # cache keeps them with the tokenizer and under HF_HOME.
            model = HuggingFaceEmbedding(
                model_name=settings.model, device=settings.device, embed_batch_size=settings.batch_size,
                cache_folder=HF_HUB_CACHE,
            )
            cached = (model, HuggingFaceWindow(settings.model))
            _LOCAL_MODELS[key] = cached
        return cached


def is_transient_error(exc: BaseException) -> bool:
    """Rate limits, server errors, timeouts and dropped connections are worth retrying."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status > 0:
        return status in {408, 409, 425, 429} or status >= 500
    return isinstance(exc, openai.APIConnectionError | httpx.TransportError | ConnectionError | TimeoutError)


def _retry_after_s(exc: BaseException | None) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    value = headers.get("retry-after") if headers is not None else None
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


def _retry_wait(base_s: float) -> Callable[[RetryCallState], float]:
    def wait(state: RetryCallState) -> float:
        retry_after = _retry_after_s(state.outcome.exception() if state.outcome else None)
        if retry_after is not None:
            return min(retry_after, _MAX_RETRY_AFTER_S)
        delay = min(_MAX_BACKOFF_S, base_s * 2 ** (state.attempt_number - 1))
        return delay + random.uniform(0, base_s / 2)  # noqa: S311 - jitter, not cryptography

    return wait


def _log_retry(state: RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    logger.warning("embedding_retry", attempt=state.attempt_number, error=_describe(exc))


def _describe(exc: BaseException | None) -> str:
    return f"{type(exc).__name__}: {str(exc)[:300]}" if exc is not None else "unknown error"


# --- service -------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class EmbeddingIdentity:
    """What makes two vectors comparable. Stored with each collection and checked before use."""

    provider: str
    model: str
    dimension: int

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(f"{self.provider}\x1f{self.model}\x1f{self.dimension}".encode()).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    vectors: list[list[float]]
    truncated: list[bool]
    cache_hits: int


class EmbeddingService:
    def __init__(
        self,
        settings: EmbeddingSettings,
        *,
        redis: Redis | None = None,
        backend: EmbeddingBackend | None = None,
    ) -> None:
        self._settings = settings
        # A bytes client (decode_responses=False): vectors are cached as float32 bytes.
        self._redis = redis if settings.cache_enabled else None
        self._backend = backend
        self._identity: EmbeddingIdentity | None = None
        self._start_lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(settings.concurrency)
        self._cache_paused_until = 0.0
        query, document = default_instructions(settings.model)
        self.query_instruction = query if settings.query_instruction is None else settings.query_instruction
        self.document_instruction = (
            document if settings.document_instruction is None else settings.document_instruction
        )

    async def start(self) -> EmbeddingIdentity:
        """Load the provider and probe its dimension. Safe to call repeatedly."""
        async with self._start_lock:
            if self._identity is not None:
                return self._identity
            if self._backend is None:
                self._backend = await asyncio.to_thread(create_backend, self._settings)
            probe = await self._call_backend(self._backend, ["dimension probe"])
            dimension = len(probe[0])
            if self._settings.dimension is not None and dimension != self._settings.dimension:
                raise ConfigurationError(
                    f"Embedding model '{self._backend.model_name}' returns {dimension}-dimensional vectors, "
                    f"but EMBEDDING_DIMENSION is {self._settings.dimension}.",
                    details={"model_dimension": dimension, "configured_dimension": self._settings.dimension},
                )
            self._identity = EmbeddingIdentity(self._backend.provider, self._backend.model_name, dimension)
            logger.info(
                "embedding_model_ready", provider=self._backend.provider, model=self._backend.model_name,
                dimension=dimension, max_input_tokens=self._backend.max_input_tokens,
            )
            return self._identity

    @property
    def identity(self) -> EmbeddingIdentity:
        if self._identity is None:
            raise RuntimeError("EmbeddingService.start() has not been called")
        return self._identity

    @property
    def max_input_tokens(self) -> int:
        if self._backend is None:
            raise RuntimeError("EmbeddingService.start() has not been called")
        return self._backend.max_input_tokens

    async def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        return await self._embed([self.document_instruction + text for text in texts])

    async def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise InvalidRequestError("The query is empty.")
        return (await self._embed([self.query_instruction + text])).vectors[0]

    async def _embed(self, texts: list[str]) -> EmbeddingResult:
        identity = await self.start()
        backend = self._backend
        assert backend is not None
        if not texts:
            return EmbeddingResult([], [], 0)
        fitted = await asyncio.to_thread(backend.window.fit, texts, backend.max_input_tokens)
        inputs = [text for text, _ in fitted]
        keys = [self._cache_key(identity, text) for text in inputs]
        vectors = await self._cache_get(keys, identity.dimension)

        # Embed each distinct missing input once.
        pending: dict[str, list[int]] = {}
        for index, vector in enumerate(vectors):
            if vector is None:
                pending.setdefault(inputs[index], []).append(index)
        cache_hits = len(inputs) - sum(len(indices) for indices in pending.values())
        if pending:
            unique = list(pending)
            size = self._settings.batch_size
            batches = [unique[i:i + size] for i in range(0, len(unique), size)]
            try:
                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(self._embed_batch(backend, batch, identity.dimension))
                             for batch in batches]
            except ExceptionGroup as errors:
                raise errors.exceptions[0] from None
            fresh: dict[str, list[float]] = {}
            for batch, task in zip(batches, tasks, strict=True):
                fresh.update(zip(batch, task.result(), strict=True))
            for text, indices in pending.items():
                for index in indices:
                    vectors[index] = fresh[text]
            await self._cache_set({keys[indices[0]]: fresh[text] for text, indices in pending.items()})
        complete = [vector for vector in vectors if vector is not None]
        assert len(complete) == len(inputs)
        return EmbeddingResult(vectors=complete, truncated=[flag for _, flag in fitted], cache_hits=cache_hits)

    async def _embed_batch(self, backend: EmbeddingBackend, batch: list[str], dimension: int) -> list[list[float]]:
        async with self._semaphore:
            vectors = await self._call_backend(backend, batch)
        if len(vectors) != len(batch) or any(len(vector) != dimension for vector in vectors):
            raise EmbeddingError(
                f"Embedding provider returned {len(vectors)} vectors for {len(batch)} inputs "
                f"or a dimension other than {dimension}."
            )
        return vectors

    async def _call_backend(self, backend: EmbeddingBackend, batch: list[str]) -> list[list[float]]:
        if backend.local:
            try:
                return await asyncio.to_thread(backend.model.get_text_embedding_batch, batch)
            except Exception as exc:
                raise EmbeddingError(f"Local embedding model failed: {_describe(exc)}") from exc
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._settings.max_attempts),
            wait=_retry_wait(self._settings.retry_backoff_base_s),
            retry=retry_if_exception(is_transient_error),
            before_sleep=_log_retry,
            reraise=True,
        )

        async def attempt() -> list[list[float]]:
            return await backend.model.aget_text_embedding_batch(batch)

        try:
            return await retrying(attempt)
        except Exception as exc:
            raise EmbeddingError(
                f"Embedding provider request failed: {_describe(exc)}",
                details={"provider": backend.provider, "transient": is_transient_error(exc)},
            ) from exc

    # --- cache ---------------------------------------------------------------------------
    @staticmethod
    def _cache_key(identity: EmbeddingIdentity, text: str) -> str:
        return f"{_CACHE_PREFIX}:{identity.fingerprint}:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"

    def _cache_usable(self) -> bool:
        return self._redis is not None and time.monotonic() >= self._cache_paused_until

    async def _cache_get(self, keys: list[str], dimension: int) -> list[list[float] | None]:
        if self._redis is None or not self._cache_usable():
            return [None] * len(keys)
        try:
            values = await self._redis.mget(keys)
        except (RedisError, OSError) as exc:
            self._cache_failed(exc)
            return [None] * len(keys)
        return [
            np.frombuffer(value, dtype="<f4").tolist()
            if isinstance(value, bytes) and len(value) == dimension * 4 else None
            for value in values
        ]

    async def _cache_set(self, entries: dict[str, list[float]]) -> None:
        if self._redis is None or not entries or not self._cache_usable():
            return
        try:
            async with self._redis.pipeline(transaction=False) as pipe:
                for key, vector in entries.items():
                    pipe.set(key, np.asarray(vector, dtype="<f4").tobytes(), ex=self._settings.cache_ttl_s)
                await pipe.execute()
        except (RedisError, OSError) as exc:
            self._cache_failed(exc)

    def _cache_failed(self, exc: Exception) -> None:
        self._cache_paused_until = time.monotonic() + _CACHE_PAUSE_S
        logger.warning("embedding_cache_unavailable", error=_describe(exc), paused_s=_CACHE_PAUSE_S)
