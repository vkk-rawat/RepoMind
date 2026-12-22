from __future__ import annotations

import pytest

from app.core.config import GitHubSettings
from app.core.exceptions import InvalidRepositoryURLError, NotFoundError, RepositoryRejectedError
from app.ingestion.github_client import (
    RemoteRefs,
    RepositoryMetadata,
    check_repository_allowed,
    normalize_subdirectory,
    parse_github_url,
    resolve_ref,
)


@pytest.mark.parametrize(
    ("url", "owner", "repo", "tree_path"),
    [
        ("https://github.com/fastapi/fastapi", "fastapi", "fastapi", ()),
        ("https://github.com/fastapi/fastapi/", "fastapi", "fastapi", ()),
        ("https://github.com/fastapi/fastapi.git", "fastapi", "fastapi", ()),
        ("github.com/fastapi/fastapi", "fastapi", "fastapi", ()),
        ("http://www.github.com/fastapi/fastapi", "fastapi", "fastapi", ()),
        ("https://GitHub.com/fastapi/fastapi?tab=readme-ov-file#install", "fastapi", "fastapi", ()),
        ("  https://github.com/a-b/c.d_e  ", "a-b", "c.d_e", ()),
        ("https://github.com/o/r/tree/main", "o", "r", ("main",)),
        ("https://github.com/o/r/tree/feature/x/src/app", "o", "r", ("feature", "x", "src", "app")),
        ("https://github.com/o/r/tree/release%2F1.0", "o", "r", ("release", "1.0")),
        ("https://github.com/o/r.git/tree/main", "o", "r", ("main",)),
    ],
)
def test_parse_valid_urls(url: str, owner: str, repo: str, tree_path: tuple[str, ...]) -> None:
    parsed = parse_github_url(url)
    assert (parsed.owner, parsed.repo, parsed.tree_path) == (owner, repo, tree_path)
    assert parsed.clone_url == f"https://github.com/{owner}/{repo}.git"


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "https://gitlab.com/o/r",
        "https://gist.github.com/o/abc",
        "https://raw.githubusercontent.com/o/r/main/README.md",
        "https://github.com.evil.example/o/r",
        "https://evil.example/github.com/o/r",
        "https://user:pass@github.com/o/r",
        "https://token@github.com/o/r",
        "https://github.com:8443/o/r",
        "ftp://github.com/o/r",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://github.com/onlyowner",
        "https://github.com/o/r/blob/main/README.md",
        "https://github.com/o/r/issues/1",
        "https://github.com/o/r/tree",
        "https://github.com/-bad/r",
        "https://github.com/o/..",
        "https://github.com/o/r/tree/main/../../etc",
        "https://github.com/o/r/tree/main/%2E%2E/x",
        "https://github.com/o/r/tree/main%2F..%2Fx",
        "https://github.com/o/r/tree/main/a%5Cb",
        "https://github.com\\@evil.example/o/r",
        "https://github.com/o/r\n/tree/main",
        "https://github.com/o/r/tree/ma\x00in",
        "https://github.com/" + "a" * 40 + "/r",
        "https://github.com/o/" + "r" * 2100,
    ],
)
def test_parse_rejects_invalid_urls(url: str) -> None:
    with pytest.raises(InvalidRepositoryURLError):
        parse_github_url(url)


REFS = RemoteRefs(
    branches={"main": "a" * 40, "feature": "b" * 40, "feature/x": "c" * 40},
    tags={"v1.0": "d" * 40},
)


def test_resolve_default_branch_when_no_tree_path() -> None:
    resolved = resolve_ref((), REFS, "main")
    assert (resolved.ref, resolved.ref_type, resolved.commit_sha, resolved.subdirectory) == (
        "main", "branch", "a" * 40, "",
    )


def test_resolve_prefers_longest_branch_name() -> None:
    resolved = resolve_ref(("feature", "x", "src", "app"), REFS, "main")
    assert (resolved.ref, resolved.subdirectory) == ("feature/x", "src/app")


def test_resolve_shorter_branch_when_longer_does_not_exist() -> None:
    resolved = resolve_ref(("feature", "y"), REFS, "main")
    assert (resolved.ref, resolved.subdirectory) == ("feature", "y")


def test_resolve_tag_and_commit() -> None:
    assert resolve_ref(("v1.0",), REFS, "main").ref_type == "tag"
    sha = "0123456789abcdef0123456789abcdef01234567"
    resolved = resolve_ref((sha.upper(), "docs"), REFS, "main")
    assert (resolved.ref, resolved.ref_type, resolved.subdirectory) == (sha, "commit", "docs")


def test_resolve_unknown_ref() -> None:
    with pytest.raises(NotFoundError):
        resolve_ref(("nope",), REFS, "main")


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, ""), ("", ""), ("/src/", "src"), ("src\\app", "src/app"), ("a//b", "a/b")],
)
def test_normalize_subdirectory(value: str | None, expected: str) -> None:
    assert normalize_subdirectory(value) == expected


def test_normalize_subdirectory_rejects_traversal() -> None:
    with pytest.raises(InvalidRepositoryURLError):
        normalize_subdirectory("src/../../etc")


def _metadata(**overrides: object) -> RepositoryMetadata:
    values: dict[str, object] = {
        "owner": "octo", "name": "repo", "full_name": "octo/repo", "description": None,
        "default_branch": "main", "size_kb": 1024, "private": False, "visibility": "public",
        "archived": False, "fork": False, "html_url": "https://github.com/octo/repo", "stars": 1,
        "topics": (), "license": None, "pushed_at": None,
    }
    values.update(overrides)
    return RepositoryMetadata(**values)  # type: ignore[arg-type]


def test_repository_allowed_by_default() -> None:
    check_repository_allowed(_metadata(), GitHubSettings(_env_file=None))


@pytest.mark.parametrize(
    ("metadata", "settings"),
    [
        (_metadata(private=True, visibility="private"), GitHubSettings(_env_file=None)),
        (_metadata(size_kb=600 * 1024), GitHubSettings(_env_file=None, max_repo_size_mb=500)),
        (_metadata(), GitHubSettings(_env_file=None, allowed_owners=["someone-else"])),
        (_metadata(owner="Octo"), GitHubSettings(_env_file=None, denied_owners=["octo"])),
    ],
)
def test_repository_rejected(metadata: RepositoryMetadata, settings: GitHubSettings) -> None:
    with pytest.raises(RepositoryRejectedError):
        check_repository_allowed(metadata, settings)


def test_owner_lists_accept_comma_separated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_ALLOWED_OWNERS", "fastapi, octocat")
    assert GitHubSettings(_env_file=None).allowed_owners == ["fastapi", "octocat"]
