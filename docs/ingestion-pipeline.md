# Ingestion pipeline

This document describes how RepoMind turns a GitHub URL into per-file text documents.
It covers stages 1 to 4, which are implemented. Parsing, chunking, embedding and
indexing get their own sections here as they land.

```
GitHub URL
  -> 1. URL validation                 app/ingestion/github_client.py
  -> 2. Metadata and access checks     app/ingestion/github_client.py   (GitHub REST API)
  -> 3. Ref resolution and checkout    app/ingestion/git_workspace.py   (git protocol)
  -> 4. GitIngest digest               app/ingestion/gitingest_service.py
       per-file SourceFile records, skipped-file report, directory tree, summary
```

Repository content is untrusted throughout. Nothing from a checkout is ever executed:
git hooks are disabled, symlinks are not followed, and files are only read.

## 1. URL validation

`parse_github_url()` accepts:

| Form | Example |
|---|---|
| Repository | `https://github.com/owner/repo` (also `.git`, no scheme, `www.`) |
| Branch, tag or commit | `https://github.com/owner/repo/tree/<ref>` |
| Subdirectory | `https://github.com/owner/repo/tree/<ref>/<path>` |

Query strings and fragments are ignored. Everything else is rejected with
`invalid_repository_url`:

- hosts other than `github.com` (including look-alikes like `github.com.evil.example`);
- credentials (`user:pass@`, `token@`), ports, non-HTTP(S) schemes;
- control characters, URLs over 2,048 characters;
- invalid owner or repository names (GitHub's own naming rules);
- `..` or `.` segments and backslashes, whether literal or percent-encoded;
- `/blob/`, `/issues/` and other non-tree paths.

The clone URL is rebuilt from the validated owner and name. User input never reaches git
directly, which is the main SSRF control.

## 2. Metadata and access checks

`GitHubClient` reads `GET /repos/{owner}/{repo}` and `/languages`: description, default
branch, visibility, size, archived/fork flags, topics, license and stars.

- **Rate limits.** An exhausted primary limit fails fast with `github_rate_limited` and the
  reset time. A secondary limit is retried when `Retry-After` is at most 60 seconds.
- **Retries.** 5xx responses and transport errors are retried with exponential backoff and
  jitter (`GITHUB_MAX_ATTEMPTS`, `GITHUB_RETRY_BACKOFF_BASE_S`).
- **Redirects.** Followed only within `https://api.github.com` (renamed repositories).
- **Token.** `GITHUB_TOKEN` is optional; without it GitHub allows 60 requests per hour per IP.

`check_repository_allowed()` then enforces, before anything is cloned:

- public repositories only (private support needs per-user tokens; not built yet);
- `GITHUB_MAX_REPO_SIZE_MB` (GitHub's reported size, including history);
- optional `GITHUB_ALLOWED_OWNERS` / `GITHUB_DENIED_OWNERS` lists.

## 3. Ref resolution and checkout

`ls_remote()` lists branches and tags over the git protocol, so it spends no API quota.
`resolve_ref()` splits the part after `/tree/` into a ref and a subdirectory using the real
ref names. The longest match wins, so `tree/feature/x/src` means branch `feature/x` and
subdirectory `src` when that branch exists. A 40- or 64-character hex value is a commit SHA.

`checkout()` fetches exactly one commit into a fresh directory under
`INGEST_WORKSPACE_DIR` (default `<system temp>/repomind`):

```
git init --template=  ->  git fetch --depth 1 --no-tags origin <ref>  ->  git checkout --detach FETCH_HEAD
```

Every git command runs with:

| Setting | Effect |
|---|---|
| `GIT_CONFIG_GLOBAL=<empty file>`, `GIT_CONFIG_NOSYSTEM=1`, inherited `GIT_*` dropped | The host's git config (credential helpers, URL rewrites, autocrlf) can't interfere |
| `protocol.allow=never`, `protocol.https.allow=always`, `GIT_ALLOW_PROTOCOL=https` | No `file://`, `ssh://`, local paths or `ext::` command transports |
| `core.hooksPath=<empty dir>`, `--template=` | No hooks run |
| `core.symlinks=false` | Symlinks are written as plain files and then skipped |
| `--no-recurse-submodules`, `submodule.recurse=false` | Submodules are never fetched |
| `GIT_LFS_SKIP_SMUDGE=1` | LFS objects are not downloaded |
| `GIT_TERMINAL_PROMPT=0`, `GCM_INTERACTIVE=never`, `credential.helper=` | No credential prompts |
| `http.followRedirects=false` | No redirects to other hosts |
| Timeout (`GITHUB_CLONE_TIMEOUT_S`) | The whole process tree is killed (`taskkill /T` on Windows) |

After checkout the working-tree size is checked against `INGEST_MAX_WORKSPACE_MB`. The
checkout is a context manager: it's deleted on exit, whether ingestion succeeds or fails.
GitPython reads the commit metadata (SHA, date, summary). Network operations go through
asyncio subprocesses instead of GitPython because GitPython's timeout support doesn't work
on Windows.

## 4. GitIngest digest

GitIngest (pinned to 0.3.1) does the traversal, decides which files are text, converts
notebooks, and renders the directory tree and summary. `GitIngestService` wraps it.

### Why not `ingest_async()`

`ingest_async()` always merges GitIngest's built-in ignore list with ours. That list drops
`*.gradle` (build manifests), `pkg/` (Go source), `bin/` and `.gitignore`, which conflicts
with keeping manifests and configuration. RepoMind calls the lower-level API instead:
`parse_local_dir_path()`, then its own `ignore_patterns`, then `ingest_query()`.

### What's excluded

The default list is `DEFAULT_EXCLUDE_PATTERNS` in `app/core/config.py` (gitignore syntax):

- version control and dependency directories: `.git/`, `node_modules/`, `vendor/`, `.venv/`...
- build output and generated assets: `dist/`, `build/`, `target/`, `.next/`, `coverage/`,
  `*.min.js`, `*.map`...
- caches: `__pycache__/`, `.pytest_cache/`, `.mypy_cache/`...
- lock files: `package-lock.json`, `yarn.lock`, `pnpm-lock.yaml`, `poetry.lock`, `uv.lock`,
  `Cargo.lock`, `go.sum`... (the manifests they pin are kept);
- secrets: `.env`, `.env.local`, `.env.production`..., `*.pem`, `*.key`, `id_rsa`;
- binaries, media, fonts, archives, databases and model weights.

Kept: dependency manifests, Dockerfiles, compose files, CI workflows, `.env.example`,
`tsconfig.json` and other configuration.

Add patterns with `INGEST_EXTRA_EXCLUDE_PATTERNS` (comma-separated), or replace the whole
list with `INGEST_EXCLUDE_PATTERNS`. **Negations (`!pattern`) are rejected at startup**:
GitIngest stores patterns in an unordered set, so a negation would apply unpredictably.
That's also why `.env` variants are listed by name instead of `.env.*` plus `!.env.example`.

The repository's own `.gitignore` is **not** applied. A fresh checkout contains only
committed files, so anything a `.gitignore` matches was force-added deliberately.

### Limits and skipped files

Before GitIngest runs, the commit's tracked files (`git ls-files`) are pre-scanned. Every
file that isn't indexed is reported with a reason:

| Reason | Meaning |
|---|---|
| `excluded` | Matches an exclusion pattern |
| `symlink` | Git symlink (mode 120000); never followed |
| `too_large` | Above `INGEST_MAX_FILE_SIZE_KB` |
| `too_deep` | More than 20 directories deep (GitIngest's traversal limit) |
| `binary` | NUL bytes or mostly control characters |
| `empty` | Empty or whitespace only |
| `unreadable` | Missing, undecodable, or a newline in the file name |
| `not_in_digest` | GitIngest left it out for a reason not covered above |

GitIngest stops silently at 10,000 files or 500 MB. RepoMind fails with
`ingestion_limit_exceeded` above `INGEST_MAX_FILES` or `INGEST_MAX_TOTAL_TEXT_MB` instead,
and suggests selecting a subdirectory.

### Text fidelity

Line numbers must match GitHub, because citations point at them. GitIngest 0.3.1 has two
defects that break this, so each file's text is taken from its bytes and cross-checked
against GitIngest's output:

- **Encoding.** GitIngest tries the platform's preferred encoding first, which is cp1252 on
  Windows, so UTF-8 files come out as mojibake (`café` becomes `cafÃ©`). RepoMind decodes
  UTF-8 first, then cp1252, then latin-1.
- **Binary detection.** GitIngest strictly decodes the first 1,024 bytes as UTF-8, so a text
  file with a multibyte character straddling byte 1,024 is reported as `[Binary file]`.
  RepoMind's check looks at 8 KB and tolerates a character cut off at the sample's end.

Text is newline-normalized like Python's universal newlines (`\r\n` and `\r` become `\n`)
and a UTF-8 BOM is dropped. `content_hash` is the SHA-256 of that normalized text, so it's
the same on every platform. Disagreements with GitIngest are counted in
`DigestResult.corrections`.

Notebooks (`.ipynb`) use GitIngest's conversion. Their `line_numbers_exact` is `False`,
because lines refer to the converted text, not the JSON on GitHub.

### Digest integrity

The digest is split back into files on GitIngest's `FILE:` headers. A header counts only
for a path that's really in the commit, and each path only once. File text never comes from
slicing the digest, so a fake header inside one file's content can't alter another file.

### Performance patch

GitIngest 0.3.1 recompiles every exclusion pattern for every path it visits (about 6 ms per
path with ~150 patterns). `gitingest_service.py` replaces its `_should_exclude` with a version
that compiles the pattern set once. Matching is identical.

## Verifying a repository

```
cd backend
uv run python -m app.cli preview https://github.com/owner/repo [--branch REF] [--subdir PATH] [--report out.json]
```

`preview` runs stages 1 to 4 without touching the database, then audits the digest against
an independent walk of the checkout:

1. the digest's file set equals the files on disk minus the skipped ones;
2. no manifest, Dockerfile or CI workflow was excluded;
3. no lock file, `node_modules/` path or excluded pattern leaked into the digest;
4. every file's line count matches the file on disk.

It exits with 0 when all checks pass, 1 when one fails, and 2 on errors such as a rate limit.
