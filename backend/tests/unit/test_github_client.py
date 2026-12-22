from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import httpx
import pytest

from app.core.config import GitHubSettings
from app.core.exceptions import GitHubRateLimitError, NotFoundError, UpstreamError
from app.ingestion.github_client import GitHubClient

REPO_PAYLOAD = {
    "owner": {"login": "octo"},
    "name": "repo",
    "full_name": "octo/repo",
    "description": "A test repository",
    "default_branch": "trunk",
    "size": 2048,
    "private": False,
    "visibility": "public",
    "archived": False,
    "fork": False,
    "html_url": "https://github.com/octo/repo",
    "stargazers_count": 7,
    "topics": ["rag", "search"],
    "license": {"spdx_id": "MIT", "name": "MIT License"},
    "pushed_at": "2026-01-02T03:04:05Z",
}


class Recorder:
    """An httpx MockTransport handler that replays canned responses and records requests."""

    def __init__(self, *responses: httpx.Response | Callable[[httpx.Request], httpx.Response] | Exception):
        self._responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item(request) if callable(item) else item


def _client(recorder: Recorder, settings: GitHubSettings) -> GitHubClient:
    return GitHubClient(settings, transport=httpx.MockTransport(recorder))


async def test_get_repository_parses_metadata(github_settings: GitHubSettings) -> None:
    recorder = Recorder(httpx.Response(200, json=REPO_PAYLOAD))
    async with _client(recorder, github_settings) as client:
        metadata = await client.get_repository("octo", "repo")

    assert metadata.full_name == "octo/repo"
    assert metadata.default_branch == "trunk"
    assert metadata.size_kb == 2048
    assert metadata.topics == ("rag", "search")
    assert metadata.license == "MIT"
    assert metadata.pushed_at == datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    request = recorder.requests[0]
    assert request.url == "https://api.github.com/repos/octo/repo"
    assert request.headers["X-GitHub-Api-Version"] == "2022-11-28"
    assert "Authorization" not in request.headers


async def test_token_is_sent_as_bearer() -> None:
    settings = GitHubSettings(_env_file=None, token="ghp_example", retry_backoff_base_s=0.0)
    recorder = Recorder(httpx.Response(200, json={"Python": 100}))
    async with _client(recorder, settings) as client:
        assert await client.get_languages("octo", "repo") == {"Python": 100}
    assert recorder.requests[0].headers["Authorization"] == "Bearer ghp_example"


async def test_not_found(github_settings: GitHubSettings) -> None:
    recorder = Recorder(httpx.Response(404, json={"message": "Not Found"}))
    async with _client(recorder, github_settings) as client:
        with pytest.raises(NotFoundError) as excinfo:
            await client.get_repository("octo", "missing")
    assert excinfo.value.code == "repository_not_found"
    assert len(recorder.requests) == 1


async def test_primary_rate_limit_fails_fast_with_reset_time(github_settings: GitHubSettings) -> None:
    headers = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1767225600"}
    recorder = Recorder(httpx.Response(403, headers=headers, json={"message": "API rate limit exceeded"}))
    async with _client(recorder, github_settings) as client:
        with pytest.raises(GitHubRateLimitError) as excinfo:
            await client.get_repository("octo", "repo")
    assert excinfo.value.reset_at == datetime(2026, 1, 1, tzinfo=UTC)
    assert "GITHUB_TOKEN" in excinfo.value.message
    assert len(recorder.requests) == 1  # not retried


async def test_short_secondary_rate_limit_is_retried(github_settings: GitHubSettings) -> None:
    recorder = Recorder(
        httpx.Response(403, headers={"retry-after": "0"}, json={"message": "secondary rate limit"}),
        httpx.Response(200, json=REPO_PAYLOAD),
    )
    async with _client(recorder, github_settings) as client:
        metadata = await client.get_repository("octo", "repo")
    assert metadata.name == "repo"
    assert len(recorder.requests) == 2


async def test_long_secondary_rate_limit_fails_fast(github_settings: GitHubSettings) -> None:
    recorder = Recorder(httpx.Response(429, headers={"retry-after": "3600"}))
    async with _client(recorder, github_settings) as client:
        with pytest.raises(GitHubRateLimitError):
            await client.get_repository("octo", "repo")
    assert len(recorder.requests) == 1


async def test_server_errors_are_retried_then_succeed(github_settings: GitHubSettings) -> None:
    recorder = Recorder(httpx.Response(502), httpx.Response(503), httpx.Response(200, json=REPO_PAYLOAD))
    async with _client(recorder, github_settings) as client:
        await client.get_repository("octo", "repo")
    assert len(recorder.requests) == 3


async def test_persistent_server_errors_raise_upstream_error(github_settings: GitHubSettings) -> None:
    recorder = Recorder(httpx.Response(500), httpx.Response(500), httpx.Response(500))
    async with _client(recorder, github_settings) as client:
        with pytest.raises(UpstreamError) as excinfo:
            await client.get_repository("octo", "repo")
    assert excinfo.value.details == {"status_code": 500}
    assert len(recorder.requests) == 3


async def test_transport_errors_are_retried(github_settings: GitHubSettings) -> None:
    recorder = Recorder(
        httpx.ConnectError("boom"), httpx.ReadTimeout("slow"), httpx.Response(200, json=REPO_PAYLOAD)
    )
    async with _client(recorder, github_settings) as client:
        await client.get_repository("octo", "repo")
    assert len(recorder.requests) == 3


async def test_transport_errors_exhausted(github_settings: GitHubSettings) -> None:
    recorder = Recorder(httpx.ConnectError("a"), httpx.ConnectError("b"), httpx.ConnectError("c"))
    async with _client(recorder, github_settings) as client:
        with pytest.raises(UpstreamError, match="Could not reach"):
            await client.get_repository("octo", "repo")


async def test_bad_token_reports_auth_failure(github_settings: GitHubSettings) -> None:
    recorder = Recorder(httpx.Response(401, json={"message": "Bad credentials"}))
    async with _client(recorder, github_settings) as client:
        with pytest.raises(UpstreamError) as excinfo:
            await client.get_repository("octo", "repo")
    assert excinfo.value.code == "github_auth_failed"


async def test_follows_redirects_within_the_api(github_settings: GitHubSettings) -> None:
    recorder = Recorder(
        httpx.Response(301, headers={"location": "https://api.github.com/repositories/42"}),
        httpx.Response(200, json=REPO_PAYLOAD),
    )
    async with _client(recorder, github_settings) as client:
        await client.get_repository("old-owner", "repo")
    assert str(recorder.requests[1].url) == "https://api.github.com/repositories/42"


@pytest.mark.parametrize(
    "location",
    ["https://evil.example/repos/octo/repo", "http://api.github.com/repos/octo/repo", "http://169.254.169.254/"],
)
async def test_refuses_redirects_outside_the_api(github_settings: GitHubSettings, location: str) -> None:
    recorder = Recorder(httpx.Response(302, headers={"location": location}))
    async with _client(recorder, github_settings) as client:
        with pytest.raises(UpstreamError, match="unexpected location"):
            await client.get_repository("octo", "repo")
    assert len(recorder.requests) == 1
