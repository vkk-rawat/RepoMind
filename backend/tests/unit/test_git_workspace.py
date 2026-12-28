from __future__ import annotations

import asyncio
import os
import stat
import subprocess
import time
from pathlib import Path

import pytest

from app.core.exceptions import GitOperationError, NotFoundError
from app.ingestion.git_workspace import (
    GitRunner,
    _classify_git_error,
    checkout,
    ls_remote,
    parse_ls_files,
    parse_ls_remote,
    remove_tree,
)

A, B, C, D, E = ("a" * 40, "b" * 40, "c" * 40, "d" * 40, "e" * 40)


def test_parse_ls_remote_peels_annotated_tags() -> None:
    output = (
        f"{A}\trefs/heads/main\n"
        f"{B}\trefs/heads/feature/x\n"
        f"{C}\trefs/tags/v1.0\n"  # annotated tag object...
        f"{D}\trefs/tags/v1.0^{{}}\n"  # ...and the commit it points to
        f"{E}\trefs/tags/v0.9\n"  # lightweight tag
        f"{A}\trefs/pull/1/head\n"
        "\n"
    )
    refs = parse_ls_remote(output)
    assert refs.branches == {"main": A, "feature/x": B}
    assert refs.tags == {"v1.0": D, "v0.9": E}


def test_parse_ls_files_skips_submodules_and_keeps_odd_names() -> None:
    output = (
        f"100644 {A} 0\tsrc/app.py\0"
        f"100755 {A} 0\tscripts/run.sh\0"
        f"120000 {B} 0\tlink\0"
        f"160000 {C} 0\tvendor/submodule\0"
        f"100644 {A} 0\tdocs/my file é.md\0"
    )
    files = parse_ls_files(output)
    assert [f.path for f in files] == ["src/app.py", "scripts/run.sh", "link", "docs/my file é.md"]
    assert [f.is_symlink for f in files] == [False, False, True, False]


@pytest.mark.parametrize(
    ("message", "error", "code"),
    [
        ("remote: Repository not found.\nfatal: repository 'https://github.com/o/r.git/' not found",
         NotFoundError, "repository_not_found"),
        ("fatal: could not read Username for 'https://github.com': terminal prompts disabled",
         NotFoundError, "repository_not_found"),
        ("fatal: couldn't find remote ref refs/heads/nope", NotFoundError, "ref_not_found"),
        ("error: Server does not allow request for unadvertised object 1234", NotFoundError, "ref_not_found"),
        ("fatal: unable to access 'https://github.com/o/r.git/': Could not resolve host: github.com",
         GitOperationError, "git_error"),
    ],
)
def test_classify_git_error(message: str, error: type[Exception], code: str) -> None:
    result = _classify_git_error("fetch", message)
    assert type(result) is error
    assert result.code == code  # type: ignore[attr-defined]


def test_runner_env_ignores_inherited_git_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'core.hooksPath=/tmp/hooks'")
    env = GitRunner(tmp_path / "ws")._env()
    assert "GIT_DIR" not in env
    assert "GIT_CONFIG_PARAMETERS" not in env
    assert env["GIT_ALLOW_PROTOCOL"] == "https"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert Path(env["GIT_CONFIG_GLOBAL"]).read_text() == ""


@pytest.fixture
def local_bare_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "local.git"
    subprocess.run(["git", "init", "--bare", "--quiet", str(repo)], check=True)
    return repo


@pytest.mark.parametrize("form", ["path", "file-url"])
async def test_non_https_transports_are_refused(tmp_path: Path, local_bare_repo: Path, form: str) -> None:
    runner = GitRunner(tmp_path / "ws")
    url = str(local_bare_repo) if form == "path" else local_bare_repo.as_uri()
    with pytest.raises(GitOperationError, match="not allowed"):
        await ls_remote(runner, url)


async def test_ext_transport_is_refused(tmp_path: Path) -> None:
    # "ext::" runs an arbitrary command; it must never be reachable.
    marker = tmp_path / "pwned"
    runner = GitRunner(tmp_path / "ws")
    with pytest.raises(GitOperationError, match="not allowed"):
        await ls_remote(runner, f"ext::git --version > {marker}")
    assert not marker.exists()


async def test_failed_checkout_removes_its_workspace(tmp_path: Path, local_bare_repo: Path) -> None:
    runner = GitRunner(tmp_path / "ws")
    with pytest.raises(GitOperationError):
        async with checkout(
            runner, local_bare_repo.as_uri(), ref="main", ref_type="branch", timeout_s=30, max_workspace_mb=10
        ):
            pytest.fail("checkout should not have succeeded")
    leftovers = {p.name for p in runner.base_dir.iterdir()}
    assert leftovers == {".empty-hooks", ".empty-gitconfig"}


async def test_hung_git_command_times_out_and_is_killed(tmp_path: Path) -> None:
    async def never_answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.read()  # swallow the TLS hello; return when git hangs up
        except ConnectionError:
            pass
        writer.close()

    server = await asyncio.start_server(never_answer, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    runner = GitRunner(tmp_path / "ws")
    started = time.monotonic()
    try:
        with pytest.raises(GitOperationError) as excinfo:
            await runner.run("ls-remote", f"https://127.0.0.1:{port}/o/r.git", timeout_s=1.5)
    finally:
        server.close()
        await server.wait_closed()
    assert excinfo.value.code == "git_timeout"
    assert time.monotonic() - started < 15


def test_remove_tree_deletes_read_only_files(tmp_path: Path) -> None:
    pack_dir = tmp_path / "ws" / ".git" / "objects" / "pack"
    pack_dir.mkdir(parents=True)
    pack = pack_dir / "pack-1.idx"
    pack.write_bytes(b"x")
    os.chmod(pack, stat.S_IREAD)
    remove_tree(tmp_path / "ws")
    assert not (tmp_path / "ws").exists()
    remove_tree(tmp_path / "ws")  # already gone: no error
