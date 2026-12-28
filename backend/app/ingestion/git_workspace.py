"""Safe, shallow checkouts of GitHub repositories.

Every git command runs with:
- the user's global and system git config ignored (no credential helpers, no URL rewrites,
  no autocrlf surprises), plus ``-c`` overrides that disable hooks, symlinks, submodules,
  LFS smudging and every transport except https;
- no terminal or GUI credential prompts;
- a hard timeout that kills the whole process tree.

Repository content is only ever read. Nothing from the checkout is executed.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import stat
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import git

from app.core.exceptions import GitOperationError, IngestionLimitError, NotFoundError
from app.core.logging import get_logger
from app.ingestion.github_client import RefType, RemoteRefs

logger = get_logger(__name__)

_MODE_SYMLINK = "120000"
_MODE_GITLINK = "160000"  # submodule pointer; never checked out


@dataclass(frozen=True, slots=True)
class TrackedFile:
    path: str  # repository-relative POSIX path
    mode: str

    @property
    def is_symlink(self) -> bool:
        return self.mode == _MODE_SYMLINK


@dataclass(frozen=True, slots=True)
class CommitInfo:
    sha: str
    committed_at: datetime
    summary: str


class GitRunner:
    """Runs git with a hardened environment and per-command timeouts."""

    def __init__(self, base_dir: Path, *, default_timeout_s: float = 120.0) -> None:
        self._base_dir = base_dir
        self._default_timeout_s = default_timeout_s
        base_dir.mkdir(parents=True, exist_ok=True)
        self._empty_hooks_dir = base_dir / ".empty-hooks"
        self._empty_hooks_dir.mkdir(exist_ok=True)
        self._empty_config = base_dir / ".empty-gitconfig"
        self._empty_config.touch(exist_ok=True)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def _env(self) -> dict[str, str]:
        # Drop inherited GIT_* variables (GIT_DIR, GIT_CONFIG_*...) that could redirect git.
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
        env.update(
            {
                "GIT_TERMINAL_PROMPT": "0",
                "GCM_INTERACTIVE": "never",
                "GIT_LFS_SKIP_SMUDGE": "1",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": str(self._empty_config),
                "GIT_ALLOW_PROTOCOL": "https",
            }
        )
        return env

    def _config_args(self) -> list[str]:
        overrides = {
            "core.hooksPath": str(self._empty_hooks_dir),
            "core.symlinks": "false",
            "core.fsmonitor": "false",
            "core.autocrlf": "false",
            "core.longpaths": "true",
            "protocol.allow": "never",
            "protocol.https.allow": "always",
            "http.followRedirects": "false",
            "credential.helper": "",
            "submodule.recurse": "false",
            "advice.detachedHead": "false",
        }
        args: list[str] = []
        for key, value in overrides.items():
            args += ["-c", f"{key}={value}"]
        return args

    async def run(self, *args: str, cwd: Path | None = None, timeout_s: float | None = None) -> str:
        timeout = timeout_s or self._default_timeout_s
        command = ["git", *self._config_args(), *args]
        kwargs: dict[str, object] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = 0x00000200  # CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(cwd) if cwd else None,
            env=self._env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **kwargs,  # type: ignore[arg-type]
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except TimeoutError as exc:
            await _kill_process_tree(process)
            raise GitOperationError(
                f"git {args[0]} timed out after {timeout:.0f}s.", code="git_timeout"
            ) from exc
        if process.returncode != 0:
            message = stderr.decode("utf-8", errors="replace").strip()
            raise _classify_git_error(args[0], message)
        return stdout.decode("utf-8", errors="replace")


async def _kill_process_tree(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        if sys.platform == "win32":
            # git spawns helpers (git-remote-https); kill the whole tree, not just git.exe.
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/F", "/T", "/PID", str(process.pid),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        pass
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
    except TimeoutError:
        logger.warning("git_process_kill_timeout", pid=process.pid)


def _classify_git_error(command: str, message: str) -> Exception:
    lowered = message.lower()
    if "repository not found" in lowered or "could not read username" in lowered or "authentication failed" in lowered:
        return NotFoundError("Repository not found or not public.", code="repository_not_found")
    if "couldn't find remote ref" in lowered or "not our ref" in lowered or "unadvertised object" in lowered:
        return NotFoundError("The requested branch, tag or commit does not exist.", code="ref_not_found")
    return GitOperationError(f"git {command} failed: {message[-500:]}", details={"command": command})


async def ls_remote(runner: GitRunner, clone_url: str, *, timeout_s: float = 60.0) -> RemoteRefs:
    """List branches and tags of a remote. Uses the git protocol, so no API quota is spent."""
    output = await runner.run("ls-remote", "--heads", "--tags", clone_url, timeout_s=timeout_s)
    return parse_ls_remote(output)


def parse_ls_remote(output: str) -> RemoteRefs:
    branches: dict[str, str] = {}
    tags: dict[str, str] = {}
    peeled: dict[str, str] = {}
    for line in output.splitlines():
        sha, _, ref = line.partition("\t")
        if not ref:
            continue
        if ref.startswith("refs/heads/"):
            branches[ref.removeprefix("refs/heads/")] = sha
        elif ref.startswith("refs/tags/"):
            name = ref.removeprefix("refs/tags/")
            if name.endswith("^{}"):
                peeled[name[:-3]] = sha  # annotated tag -> the commit it points to
            else:
                tags[name] = sha
    tags.update(peeled)
    return RemoteRefs(branches=branches, tags=tags)


@dataclass(frozen=True, slots=True)
class Workspace:
    """A shallow checkout of one commit."""

    root: Path
    commit: CommitInfo
    tracked_files: list[TrackedFile]
    size_bytes: int


@asynccontextmanager
async def checkout(
    runner: GitRunner,
    clone_url: str,
    *,
    ref: str,
    ref_type: RefType,
    timeout_s: float,
    max_workspace_mb: int,
) -> AsyncIterator[Workspace]:
    """Fetch exactly one commit (depth 1) into a fresh directory, and delete it on exit,
    whether ingestion succeeds or fails."""
    root = runner.base_dir / uuid.uuid4().hex[:12]
    root.mkdir(parents=True)
    try:
        await runner.run("init", "--quiet", "--template=", str(root))
        await runner.run("remote", "add", "origin", clone_url, cwd=root)
        if ref_type == "commit":
            fetch_ref = ref
        elif ref_type == "tag":
            fetch_ref = f"refs/tags/{ref}"
        else:
            fetch_ref = f"refs/heads/{ref}"
        await runner.run(
            "fetch", "--depth", "1", "--no-tags", "--no-recurse-submodules", "--quiet", "origin", fetch_ref,
            cwd=root, timeout_s=timeout_s,
        )
        await runner.run("checkout", "--quiet", "--detach", "FETCH_HEAD", cwd=root, timeout_s=timeout_s)

        commit = await asyncio.to_thread(_read_commit, root)
        listing = await runner.run("ls-files", "--stage", "-z", cwd=root)
        tracked = parse_ls_files(listing)
        size_bytes = await asyncio.to_thread(_working_tree_size, root)
        if size_bytes > max_workspace_mb * 1024 * 1024:
            raise IngestionLimitError(
                f"Checked-out repository is {size_bytes / 1024 / 1024:.0f} MB, "
                f"above the {max_workspace_mb} MB limit.",
                details={"size_mb": round(size_bytes / 1024 / 1024, 1), "limit_mb": max_workspace_mb},
            )
        logger.info(
            "repository_checked_out", ref=ref, ref_type=ref_type, commit=commit.sha,
            tracked_files=len(tracked), size_mb=round(size_bytes / 1024 / 1024, 2),
        )
        yield Workspace(root, commit, tracked, size_bytes)
    finally:
        await asyncio.to_thread(remove_tree, root)


def _read_commit(root: Path) -> CommitInfo:
    """Read HEAD's metadata with GitPython. Local and read-only, so no timeout is needed."""
    repo = git.Repo(root)
    try:
        head = repo.head.commit
        return CommitInfo(sha=head.hexsha, committed_at=head.committed_datetime, summary=str(head.summary))
    finally:
        repo.close()


def parse_ls_files(output: str) -> list[TrackedFile]:
    files: list[TrackedFile] = []
    for entry in output.split("\0"):
        if not entry:
            continue
        meta, _, path = entry.partition("\t")
        mode = meta.split(" ", 1)[0]
        if mode == _MODE_GITLINK:
            continue
        files.append(TrackedFile(path=path, mode=mode))
    return files


def _working_tree_size(root: Path) -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        if ".git" in dirnames:
            dirnames.remove(".git")
        for name in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                continue
    return total


def remove_tree(path: Path) -> None:
    """Delete a checkout. Git marks pack files read-only, which Windows refuses to delete."""

    def _on_error(func, target, _exc):  # type: ignore[no-untyped-def]
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            logger.warning("workspace_cleanup_failed", path=str(target))

    if not path.exists():
        return
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_on_error)
    else:  # pragma: no cover - Python 3.11
        shutil.rmtree(path, onerror=_on_error)
