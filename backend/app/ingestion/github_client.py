"""GitHub URL validation, repository metadata (REST API) and ref resolution.

Only ``github.com`` URLs are accepted. The URL is parsed into owner, repository and the
unresolved path after ``/tree/``; the clone URL is always rebuilt from the validated owner
and repository, never taken from user input. This is what keeps ingestion from being
pointed at arbitrary hosts (SSRF).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

import httpx
from tenacity import AsyncRetrying, RetryCallState, retry_if_exception_type, stop_after_attempt

from app.core.config import GitHubSettings
from app.core.exceptions import (
    GitHubRateLimitError,
    InvalidRepositoryURLError,
    NotFoundError,
    RepositoryRejectedError,
    UpstreamError,
)
from app.core.logging import get_logger

logger = get_logger(__name__)

GITHUB_HOSTS = frozenset({"github.com", "www.github.com"})
GITHUB_API_URL = "https://api.github.com"
_API_HOST = "api.github.com"

# GitHub usernames/orgs: alphanumerics and single hyphens, max 39 chars, no leading hyphen.
_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_URL_LENGTH = 2048

RefType = Literal["branch", "tag", "commit"]


@dataclass(frozen=True, slots=True)
class GitHubURL:
    owner: str
    repo: str
    # Segments after /tree/. Unresolved, because a branch name may itself contain slashes.
    tree_path: tuple[str, ...] = ()

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.repo}.git"

    @property
    def html_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.repo}"


def parse_github_url(raw: str) -> GitHubURL:
    """Validate a GitHub repository URL.

    Accepted forms: ``https://github.com/owner/repo``, ``.../owner/repo.git``,
    ``.../owner/repo/tree/<ref>[/<subdirectory>]`` and the same without a scheme.
    Query strings and fragments (``?tab=readme``) are ignored.
    """
    text = raw.strip()
    if not text:
        raise InvalidRepositoryURLError("Repository URL is empty.")
    if len(text) > _MAX_URL_LENGTH:
        raise InvalidRepositoryURLError("Repository URL is too long.")
    if _CONTROL_CHARS_RE.search(text):
        raise InvalidRepositoryURLError("Repository URL contains control characters.")
    if "://" not in text:
        text = f"https://{text}"

    parts = urlsplit(text)
    if parts.scheme.lower() not in {"https", "http"}:
        raise InvalidRepositoryURLError(f"Unsupported URL scheme '{parts.scheme}'. Use https://github.com/...")
    if parts.username is not None or parts.password is not None:
        raise InvalidRepositoryURLError("Repository URLs must not contain credentials.")
    try:
        port = parts.port
    except ValueError as exc:
        raise InvalidRepositoryURLError("Repository URL has an invalid port.") from exc
    if port is not None:
        raise InvalidRepositoryURLError("Repository URLs must not specify a port.")

    host = (parts.hostname or "").lower().rstrip(".")
    if host not in GITHUB_HOSTS:
        raise InvalidRepositoryURLError(
            f"Unsupported repository host '{host or parts.netloc}'. Only github.com repositories are supported.",
            details={"host": host},
        )

    # Decode before splitting, so an encoded slash or dot (%2F, %2E%2E) is validated like a literal one.
    segments = [segment for segment in unquote(parts.path).split("/") if segment]
    if len(segments) < 2:
        raise InvalidRepositoryURLError("URL must include both the owner and the repository name.")

    owner, repo = segments[0], segments[1]
    if repo.lower().endswith(".git"):
        repo = repo[:-4]
    if not _OWNER_RE.fullmatch(owner):
        raise InvalidRepositoryURLError(f"'{owner}' is not a valid GitHub owner name.")
    if not _REPO_RE.fullmatch(repo) or repo in {".", ".."}:
        raise InvalidRepositoryURLError(f"'{repo}' is not a valid GitHub repository name.")

    rest = segments[2:]
    if not rest:
        return GitHubURL(owner=owner, repo=repo)
    if rest[0] != "tree" or len(rest) < 2:
        raise InvalidRepositoryURLError(
            "Only repository URLs or /tree/<branch>[/<subdirectory>] URLs are supported."
        )
    tree_path = tuple(rest[1:])
    for segment in tree_path:
        if segment in {".", ".."} or "\\" in segment or _CONTROL_CHARS_RE.search(segment):
            raise InvalidRepositoryURLError(f"Invalid path segment '{segment}' in repository URL.")
    return GitHubURL(owner=owner, repo=repo, tree_path=tree_path)


def normalize_subdirectory(value: str | None) -> str:
    """Normalize a user-supplied subdirectory to ``a/b`` form ('' for the repository root)."""
    if not value:
        return ""
    segments = [s for s in value.replace("\\", "/").split("/") if s]
    for segment in segments:
        if segment in {".", ".."} or _CONTROL_CHARS_RE.search(segment):
            raise InvalidRepositoryURLError(f"Invalid subdirectory segment '{segment}'.")
    return "/".join(segments)


@dataclass(frozen=True, slots=True)
class RemoteRefs:
    branches: dict[str, str] = field(default_factory=dict)  # name -> commit SHA
    tags: dict[str, str] = field(default_factory=dict)  # name -> commit SHA (peeled)


@dataclass(frozen=True, slots=True)
class ResolvedRef:
    ref: str
    ref_type: RefType
    commit_sha: str | None
    subdirectory: str  # '' for the repository root


def is_commit_sha(value: str) -> bool:
    return bool(_SHA_RE.fullmatch(value.lower()))


def resolve_ref(tree_path: tuple[str, ...], refs: RemoteRefs, default_branch: str) -> ResolvedRef:
    """Split ``tree_path`` into a ref and a subdirectory using the remote's real ref names.

    The longest matching branch or tag name wins, so ``tree/feature/x/src`` resolves to
    branch ``feature/x`` with subdirectory ``src`` when that branch exists.
    """
    if not tree_path:
        return ResolvedRef(default_branch, "branch", refs.branches.get(default_branch), "")

    first = tree_path[0]
    if is_commit_sha(first):
        sha = first.lower()
        return ResolvedRef(sha, "commit", sha, normalize_subdirectory("/".join(tree_path[1:])))

    for end in range(len(tree_path), 0, -1):
        candidate = "/".join(tree_path[:end])
        subdirectory = normalize_subdirectory("/".join(tree_path[end:]))
        if candidate in refs.branches:
            return ResolvedRef(candidate, "branch", refs.branches[candidate], subdirectory)
        if candidate in refs.tags:
            return ResolvedRef(candidate, "tag", refs.tags[candidate], subdirectory)
    raise NotFoundError(f"Branch or tag '{first}' was not found in the repository.", code="ref_not_found")


@dataclass(frozen=True, slots=True)
class RepositoryMetadata:
    owner: str
    name: str
    full_name: str
    description: str | None
    default_branch: str
    size_kb: int
    private: bool
    visibility: str
    archived: bool
    fork: bool
    html_url: str
    stars: int
    topics: tuple[str, ...]
    license: str | None
    pushed_at: datetime | None


class _RetryableResponse(Exception):
    def __init__(self, status_code: int, retry_after_s: float | None = None) -> None:
        super().__init__(f"GitHub API returned {status_code}")
        self.status_code = status_code
        self.retry_after_s = retry_after_s


def _retry_wait(base_s: float):  # type: ignore[no-untyped-def]
    """Honour Retry-After when GitHub sends one; otherwise exponential backoff with jitter."""

    def wait(state: RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, _RetryableResponse) and exc.retry_after_s is not None:
            return exc.retry_after_s
        delay = min(20.0, base_s * 2 ** (state.attempt_number - 1))
        return delay + random.uniform(0, base_s / 2)  # noqa: S311

    return wait


def _parse_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


class GitHubClient:
    """Minimal async client for the GitHub REST API endpoints RepoMind needs."""

    # Secondary rate limits that ask for a longer pause than this fail fast instead of blocking a job.
    _MAX_RETRY_AFTER_S = 60.0
    _MAX_REDIRECTS = 3

    def __init__(self, settings: GitHubSettings, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._settings = settings
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "RepoMind",
        }
        if settings.token is not None:
            headers["Authorization"] = f"Bearer {settings.token.get_secret_value()}"
        self._client = httpx.AsyncClient(
            base_url=GITHUB_API_URL,
            headers=headers,
            timeout=settings.request_timeout_s,
            follow_redirects=False,
            transport=transport,
        )

    async def __aenter__(self) -> GitHubClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get_repository(self, owner: str, repo: str) -> RepositoryMetadata:
        data = (await self._get(f"/repos/{owner}/{repo}")).json()
        license_info = data.get("license") or {}
        return RepositoryMetadata(
            owner=data["owner"]["login"],
            name=data["name"],
            full_name=data["full_name"],
            description=data.get("description"),
            default_branch=data.get("default_branch") or "main",
            size_kb=int(data.get("size") or 0),
            private=bool(data.get("private")),
            visibility=data.get("visibility") or ("private" if data.get("private") else "public"),
            archived=bool(data.get("archived")),
            fork=bool(data.get("fork")),
            html_url=data.get("html_url") or f"https://github.com/{data['full_name']}",
            stars=int(data.get("stargazers_count") or 0),
            topics=tuple(data.get("topics") or ()),
            license=license_info.get("spdx_id") or license_info.get("name"),
            pushed_at=_parse_datetime(data.get("pushed_at")),
        )

    async def get_languages(self, owner: str, repo: str) -> dict[str, int]:
        data = (await self._get(f"/repos/{owner}/{repo}/languages")).json()
        return {str(name): int(size) for name, size in data.items()}

    async def _get(self, path: str) -> httpx.Response:
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(max(1, self._settings.max_attempts)),
                wait=_retry_wait(self._settings.retry_backoff_base_s),
                retry=retry_if_exception_type((httpx.TransportError, _RetryableResponse)),
                reraise=True,
            ):
                with attempt:
                    response = await self._get_following_redirects(path)
                    self._raise_for_status(response)
                    return response
        except _RetryableResponse as exc:
            raise UpstreamError(
                f"GitHub API kept failing (HTTP {exc.status_code}). Try again later.",
                details={"status_code": exc.status_code},
            ) from exc
        except httpx.TransportError as exc:
            raise UpstreamError(f"Could not reach the GitHub API: {exc.__class__.__name__}.") from exc
        raise AssertionError("unreachable")  # pragma: no cover

    async def _get_following_redirects(self, path: str) -> httpx.Response:
        url: str = path
        for _ in range(self._MAX_REDIRECTS + 1):
            response = await self._client.get(url)
            if response.status_code not in {301, 302, 307, 308}:
                return response
            location = response.headers.get("location", "")
            target = urlsplit(location)
            # Renamed or transferred repositories redirect within the API; follow only those.
            if target.scheme != "https" or target.hostname != _API_HOST:
                raise UpstreamError("GitHub API redirected to an unexpected location.")
            url = location
        raise UpstreamError("GitHub API redirected too many times.")

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if status < 400:
            remaining = response.headers.get("x-ratelimit-remaining")
            if remaining is not None and remaining.isdigit() and int(remaining) < 5:
                logger.warning("github_rate_limit_low", remaining=int(remaining))
            return

        if status in {403, 429}:
            retry_after = response.headers.get("retry-after")
            if response.headers.get("x-ratelimit-remaining") == "0":
                reset = response.headers.get("x-ratelimit-reset")
                reset_at = datetime.fromtimestamp(int(reset), tz=UTC) if reset and reset.isdigit() else None
                hint = "" if self._settings.token else " Set GITHUB_TOKEN to raise the limit."
                raise GitHubRateLimitError(f"GitHub API rate limit exhausted.{hint}", reset_at=reset_at)
            if retry_after is not None:
                wait_s = float(retry_after) if retry_after.isdigit() else self._MAX_RETRY_AFTER_S + 1
                if wait_s <= self._MAX_RETRY_AFTER_S:
                    raise _RetryableResponse(status, retry_after_s=wait_s)
                raise GitHubRateLimitError("GitHub API secondary rate limit hit.", reset_at=None)
            if status == 403:
                raise UpstreamError("GitHub API refused the request (HTTP 403).", details={"status_code": 403})

        if status == 401:
            raise UpstreamError("GitHub rejected the configured GITHUB_TOKEN (HTTP 401).", code="github_auth_failed")
        if status == 404:
            raise NotFoundError(
                "Repository not found. Check the URL; private repositories are not supported yet.",
                code="repository_not_found",
            )
        if status == 451:
            raise RepositoryRejectedError("Repository is unavailable for legal reasons (HTTP 451).")
        if status >= 500 or status == 429:
            raise _RetryableResponse(status)
        raise UpstreamError(f"GitHub API returned HTTP {status}.", details={"status_code": status})


def check_repository_allowed(metadata: RepositoryMetadata, settings: GitHubSettings) -> None:
    """Enforce visibility, size and owner restrictions before anything is cloned."""
    owner = metadata.owner.lower()
    if settings.allowed_owners and owner not in {o.lower() for o in settings.allowed_owners}:
        raise RepositoryRejectedError(f"Repositories owned by '{metadata.owner}' are not allowed on this server.")
    if owner in {o.lower() for o in settings.denied_owners}:
        raise RepositoryRejectedError(f"Repositories owned by '{metadata.owner}' are not allowed on this server.")
    if metadata.private and not settings.allow_private:
        raise RepositoryRejectedError("Private repositories are not supported yet.")
    size_mb = metadata.size_kb / 1024
    if size_mb > settings.max_repo_size_mb:
        raise RepositoryRejectedError(
            f"Repository is {size_mb:.0f} MB, above the {settings.max_repo_size_mb} MB limit.",
            details={"size_mb": round(size_mb, 1), "limit_mb": settings.max_repo_size_mb},
        )
