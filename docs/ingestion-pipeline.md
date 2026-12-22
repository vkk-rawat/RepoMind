# Ingestion pipeline

This document describes how RepoMind turns a GitHub URL into chunks with metadata and a
code graph. Stages 1 to 8 are implemented. Embedding and indexing get their own sections
here when they land in Phase 3.

```
GitHub URL
  -> 1. URL validation                 app/ingestion/github_client.py
  -> 2. Metadata and access checks     app/ingestion/github_client.py   (GitHub REST API)
  -> 3. Ref resolution and checkout    app/ingestion/git_workspace.py   (git protocol)
  -> 4. GitIngest digest               app/ingestion/gitingest_service.py
       per-file SourceFile records, skipped-file report, directory tree, summary
  -> 5. Syntax-aware parsing           app/ingestion/parser.py          (tree-sitter)
  -> 6. Chunking                       app/ingestion/chunker.py
  -> 7. Chunk metadata                 app/ingestion/metadata.py
  -> 8. Code graph                     app/ingestion/graph.py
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

## 5. Parsing

`parse_source(text, language)` parses Python, JavaScript, TypeScript, TSX, Go, Java and
Rust with the official tree-sitter grammar packages. Other languages get a result with
`supported=False` and are chunked without syntax. Per file it extracts:

| Fact | What's recorded |
|---|---|
| Definitions | Functions, classes, methods, interfaces, structs, enums, traits, impl blocks, type aliases, TypeScript namespaces, Rust modules and macros, anonymous default exports |
| Line ranges | A definition starts at the comments, decorators, annotations or attributes directly above it. A blank line, or a comment that trails the previous statement, stops the attachment. |
| Qualified names | `Class.method`, `Server.Handle` (Go receiver), `PgRepo.get` (Rust impl), `Utils.slug` (TypeScript namespace) |
| Imports | Python `import` and `from`; JS/TS `import`, `require()` and `export … from`; Go, Java and Rust `use` |
| Calls | The callee expressions in each function body (`crud.get_user`, `self.repo.save`; parts that aren't names become `?`), JSX components, and functions passed to FastAPI's `Depends()` and `Security()` |
| Base types | Superclasses, implemented and extended interfaces, Go embedded types, Rust trait impls and supertraits |
| HTTP routes | FastAPI and Flask decorators, Express-style `app.get("/x", handler)`, NestJS and Spring annotations, Go muxes (including Go 1.22 `"GET /x"` patterns), Rocket and Actix attributes, axum `.route()` |
| Tags | `database` when the file imports a known database library, `http_routes` when it registers routes |

The walk is driven by per-language tables of node types rather than tree-sitter queries,
so it doesn't depend on query syntax that changes between grammar versions. tree-sitter
recovers from syntax errors: extraction continues and `has_errors` is set.

Route paths are recorded as written at the handler. Prefixes from routers and controllers
(`APIRouter(prefix=...)`, a class-level `@RequestMapping`) aren't joined on.

## 6. Chunking

Sizes are counted in tiktoken `cl100k_base` tokens. The defaults follow the
specification and are configurable:

| Setting | Default | Meaning |
|---|---|---|
| `CHUNK_TARGET_TOKENS` | 800 | Preferred chunk size |
| `CHUNK_MAX_TOKENS` | 1200 | Hard limit, except for a single line longer than it |
| `CHUNK_OVERLAP_TOKENS` | 100 | Overlap between consecutive windows |

Settings must satisfy overlap < target <= max. Each file takes one strategy:

| File | Strategy | Chunk types |
|---|---|---|
| Code with a grammar, up to the target | The whole file | `file` |
| Code with a grammar, larger | Definitions | `function`, `class`, `method`, `module`, `function_part` |
| Markdown, reStructuredText or AsciiDoc, larger than the target | Sections | `section` |
| Anything else, up to the maximum | The whole file | `file` |
| Anything else, larger | Line windows | `window` |

**Code.**
- Every definition of at least target/8 tokens (100 by default) is its own chunk, even when
  it would fit with its neighbours. One definition per chunk keeps embeddings focused and
  gives each citation a symbol.
- Smaller definitions are packed together up to target/2 tokens. Packs stay well inside
  the 512-token window of the default embedding model.
- Small module code (imports, constants, `export default X`) joins the definition next to
  it when the result fits the maximum.
- A class larger than the target is split into its own code (signature, docstring, fields)
  and one `method` chunk per method, named `Class.method` with the class as parent. A
  closing brace stays with the last member.
- A single definition larger than the maximum is cut into overlapping line windows inside
  its own range (`function_part`). That is the only case where a definition is split.
- Module code larger than the maximum is windowed.

**Documentation.** One section per heading: ATX and setext Markdown headings, RST
underlines and AsciiDoc `=` titles. Headings inside fenced code are ignored, and each chunk
records its heading path. A section of at least target/8 tokens stands alone. A tiny
subsection joins its parent, tiny sibling sections pack together up to target/2, and a tiny
parent (a title and an intro line) joins its first child. Sections larger than the maximum
are windowed and keep their heading path.

**Windows.** Line-aligned, about the target size. A window ends early at a blank line, or at
a top-level YAML key or TOML/INI section, when one falls in its second half. Consecutive
windows overlap by at most the overlap setting. A single line longer than the maximum
(minified code) is one chunk.

**Invariants.** These are tested, and `preview` checks them on every file:

1. a chunk's text is exactly lines `start_line` to `end_line` of the file, so citations
   point at the right lines;
2. every non-blank line is in at least one chunk;
3. a chunk fits the maximum unless it is a single line;
4. chunks never start or end with a blank line.

## 7. Chunk metadata

`build_chunk_metadata()` returns a validated `ChunkMetadata`, the payload stored with each
vector (the chunk text is stored next to it). It has every field the specification
requires, and more for filtering and display:

| Field | Notes |
|---|---|
| `repository_id`, `repository_owner`, `repository_name`, `branch`, `commit_sha` | From the indexing run |
| `file_path`, `file_extension`, `programming_language` | Paths are repository-relative, also when a subdirectory was selected |
| `chunk_id` | UUID5 of repository ID, path, line range and content hash. Re-indexing an unchanged chunk overwrites the same point. |
| `chunk_type`, `chunk_index` | Type from the table above; position in the file |
| `symbol_name`, `symbol_kind`, `parent_symbol`, `signature` | The chunk's single definition, when it has one |
| `symbols` | Every definition in the chunk. A split class's own code lists the class. |
| `start_line`, `end_line` | 1-based and inclusive |
| `content_hash` | SHA-256 of the chunk text |
| `indexed_at` | UTC timestamp |
| `file_category`, `file_tags` | `source`/`test`/`docs`/`config`/`infra`/`manifest`/`other`; `database`, `http_routes` |
| `dir_prefixes` | Every parent directory, for path-prefix filters |
| `heading_path` | Section headings, for documentation |
| `line_numbers_exact` | `false` for notebooks |
| `token_count` | `cl100k_base` tokens |

## 8. Code graph

`build_graph()` turns the parse results of every file into edges. Each run parses all
files again, because a stored copy could go stale and parsing is cheap: 0.2 s for the 142
parseable files of the evaluation repository. Graph building took 0.02 s. The edges go to
the `code_edges` table, and definitions to `code_symbols`; the pipeline that writes them
arrives in Phase 3.

| Edge | From | To |
|---|---|---|
| `import` | A file | The imported file, or a package directory for Go |
| `call` | A function or method | The definition it calls |
| `inherit` | A class or type | Its base class, interface or trait |
| `route` | A route registration (`detail` holds `GET /users/{id}`) | The handler |

Every edge says how its target was found:

| Resolution | Meaning |
|---|---|
| `local` | Defined in the same file, or for Go and Java in the same package directory |
| `import` | Reached through one of the file's imports |
| `self` | A method of the enclosing class or type (`self.save()`, `this.save()`, `Self::new()`) |
| `unique_name` | No import explains it, but the repository has exactly one function or class with that name in the same language family. This is a guess and is labelled as one. |
| unresolved | A library, dynamic dispatch, or a name that can't be placed. Imports of libraries stop resolution, so `Depends()` never matches a same-named repository function. |

Modules are resolved per language:

| Language | Rule |
|---|---|
| Python | Absolute modules by path suffix, so `app.core.config` finds `backend/app/core/config.py`. The match's root directory must not itself be a package, so `import json` doesn't resolve to `utils/json.py`. Relative imports are resolved from the importer's package, and `from pkg import mod` prefers the submodule. |
| JS/TS | Relative paths with extension and `index` lookup; the path aliases `@/`, `~/`, `#/` and `$lib/` by path suffix. Bare specifiers are packages. |
| Go | Import paths under a `go.mod` module path map to package directories. Without a `go.mod`, the longest repository directory (two segments at least) that the import path ends with. |
| Java | Fully qualified class names by path suffix |
| Rust | `crate::`, `self::` and `super::` paths to `x.rs` or `x/mod.rs`. Other crates are external. |

Names imported from barrel files and package `__init__.py` files are followed to their
definition, up to five levels: JS `export * from` and `export { X } from`, Python
from-imports and Rust `pub use`.

This is not static analysis. There is no type inference, so a call on a variable
(`session.exec()`, `user.save()`) resolves only by unique name. Call edges carry the line
where the calling definition starts, not the call site.

On `fastapi/full-stack-fastapi-template` at `7578e89`:

| Edge | Total | Resolved | Unresolved |
|---|---|---|---|
| call | 1,620 | 705 (641 import, 63 local, 1 self) | 915: library calls and calls on variables |
| import | 689 | 374 | 315: external packages |
| inherit | 31 | 10 | 21: library bases such as `SQLModel` |
| route | 23 | 23 | 0 |

For example, `login_access_token` in `api/routes/login.py` resolves `crud.authenticate`
to `backend/app/crud.py` and `security.create_access_token` to
`backend/app/core/security.py`. Through the `@/client` barrel, the frontend's
`UsersService.createUser` resolves to its definition in `frontend/src/client/sdk.gen.ts`.

## Verifying a repository

```
cd backend
uv run python -m app.cli preview https://github.com/owner/repo [--branch REF] [--subdir PATH] [--report out.json]
```

`preview` runs stages 1 to 8 without touching the database or the vector store. It prints
statistics for the digest, the parse (symbols, routes, tags), the chunks (types, token
percentiles) and the code graph, then runs seven checks:

1. the digest's file set equals the files on disk minus the skipped ones;
2. no manifest, Dockerfile or CI workflow was excluded;
3. no lock file, `node_modules/` path or excluded pattern leaked into the digest;
4. every file's line count matches the file on disk;
5. every chunk's text equals its source lines;
6. every non-blank line is in a chunk;
7. every chunk fits the maximum unless it is a single line.

It exits with 0 when all checks pass, 1 when one fails, and 2 on errors such as a rate limit.
