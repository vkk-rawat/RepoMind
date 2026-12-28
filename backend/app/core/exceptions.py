"""Application error hierarchy.

Services raise these; the API layer turns them into JSON responses of the form
``{"error": {"code", "message", "details"}, "request_id"}`` with the matching status code.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any


class AppError(Exception):
    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code


class InvalidRequestError(AppError):
    status_code = 422
    code = "invalid_request"


class InvalidRepositoryURLError(InvalidRequestError):
    code = "invalid_repository_url"


class RepositoryRejectedError(AppError):
    """The repository exists but may not be indexed (private, too large, denied owner...)."""

    status_code = 422
    code = "repository_rejected"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class RateLimitedError(AppError):
    status_code = 429
    code = "rate_limited"

    def __init__(self, message: str, *, retry_after_s: int, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after_s = retry_after_s
        self.details.setdefault("retry_after_s", retry_after_s)


class UpstreamError(AppError):
    """An external service (GitHub, LLM provider, embedding provider) failed."""

    status_code = 502
    code = "upstream_error"


class GitHubRateLimitError(UpstreamError):
    status_code = 503
    code = "github_rate_limited"

    def __init__(self, message: str, *, reset_at: datetime | None, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.reset_at = reset_at
        if reset_at is not None:
            self.details.setdefault("reset_at", reset_at.isoformat())


class GitOperationError(AppError):
    status_code = 502
    code = "git_error"


class IngestionError(AppError):
    status_code = 500
    code = "ingestion_failed"


class IngestionLimitError(IngestionError):
    """The repository exceeds a configured ingestion limit."""

    status_code = 422
    code = "ingestion_limit_exceeded"


class ConfigurationError(AppError):
    """A setting is missing or inconsistent (detected at startup or first use)."""

    status_code = 500
    code = "configuration_error"


class EmbeddingError(UpstreamError):
    code = "embedding_failed"


class VectorStoreError(UpstreamError):
    code = "vector_store_unavailable"


class IndexMismatchError(ConflictError):
    """A collection or repository was indexed with a different embedding model or encoder."""

    code = "reindex_required"
