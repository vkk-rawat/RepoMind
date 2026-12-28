# RepoMind
A Retrieval-Augmented Generation system for intelligent GitHub repository exploration. Uses GitIngest and LlamaIndex to process codebases into structured documents, generate vector embeddings, and perform semantic code retrieval. Enables natural-language querying of repositories with context aware answers and source-level references.

## Status

RepoMind is being built in ten phases. This README describes only what works today.

| Phase | Scope | State |
|---|---|---|
| 1 | Repository ingestion and GitIngest integration | Done |
| 2 | Syntax-aware parsing and semantic chunking | Done |
| 3 | Embeddings, Qdrant indexing, incremental indexing, background worker | Done |
| 4 | Semantic retrieval and metadata filtering | Not started |
| 5 | Hybrid retrieval (BM25 + dense, RRF) and reranking | Not started |
| 6 | Grounded answer generation with citations | Not started |
| 7 | REST API and streaming | Not started |
| 8 | Web frontend | Not started |
| 9 | Evaluation and observability | Not started |
| 10 | Tests, documentation and deployment | Not started |

What exists now:
- GitHub URL validation, repository metadata from the GitHub API and a hardened shallow
  checkout.
- A GitIngest digest that produces exact per-file text, with a report of every skipped file.
- tree-sitter parsing for Python, JavaScript, TypeScript, Go, Java and Rust: definitions,
  imports, calls, base types and HTTP routes.
- Structure-aware chunking with line-exact ranges and the full metadata payload.
- A code graph of imports, calls, inheritance and routes, with each edge labelled by how
  it was resolved.
- Dense embeddings from a local Hugging Face model (default `BAAI/bge-small-en-v1.5`), an
  OpenAI-compatible API or Ollama, cached in Redis. BM25 sparse vectors from a code-aware
  tokenizer.
- A Qdrant index with one collection per embedding model, isolated per repository and
  checked against the configured model before every use.
- Incremental indexing: only added and modified files are re-chunked and re-embedded, and
  stale chunks are pruned. Full reindex on request or when the stored index can't be trusted.
- Background indexing jobs on a Celery worker, with progress, per-stage timings and a
  lease that keeps one job per repository.

Nothing can be searched yet: retrieval is Phase 4. See
[docs/ingestion-pipeline.md](docs/ingestion-pipeline.md).

## Requirements

- Python 3.11 to 3.13 (developed on 3.12) and [uv](https://docs.astral.sh/uv/)
- git 2.32 or newer (for `GIT_CONFIG_GLOBAL`, which isolates RepoMind from your git config)
- PostgreSQL, Redis and Qdrant (developed on PostgreSQL 17, Redis 8 and Qdrant 1.21)

Docker is optional. `docker-compose.yml` runs PostgreSQL 17, Redis 8 and Qdrant 1.21 on
127.0.0.1 for development; the application itself always runs natively. The defaults use
`127.0.0.1` rather than `localhost`: on Windows, each new connection to `localhost` waits
about 2 s for IPv6 before falling back to the IPv4 address Docker listens on.

## Local setup

```bash
# Infrastructure: either Docker...
docker compose up -d

# ...or native services:
#   PostgreSQL with this role and these databases:
#     CREATE ROLE repomind LOGIN PASSWORD 'repomind';
#     CREATE DATABASE repomind OWNER repomind;
#     CREATE DATABASE repomind_test OWNER repomind;   -- for integration tests
#   Redis on port 6379 (on Windows: Memurai, or Redis inside WSL)
#   Qdrant on port 6333 (a single binary from https://github.com/qdrant/qdrant/releases)

cd backend
uv sync                      # creates .venv and installs dependencies
cp .env.example .env         # every value has a working local default
uv run alembic upgrade head  # creates the schema
```

Point `DATABASE_URL`, `REDIS_URL` and `QDRANT_URL` in `backend/.env` at your servers if
they aren't the compose defaults. `GITHUB_TOKEN` is optional: without it the GitHub API
allows 60 requests per hour.

The first indexing run downloads the embedding model (about 135 MB for bge-small) into
the Hugging Face cache (`HF_HOME`, by default `~/.cache/huggingface`). `HF_TOKEN` raises
the download rate limit. After the first download, `HF_HUB_OFFLINE=1` skips the model's
metadata checks against huggingface.co. These three are read by the Hugging Face
libraries from the environment, not from `backend/.env`.

## Try it

Preview what RepoMind would ingest from a repository, without writing to the database:

```bash
cd backend
uv run python -m app.cli preview https://github.com/fastapi/full-stack-fastapi-template
uv run python -m app.cli preview https://github.com/owner/repo/tree/main/src --report preview.json
```

It prints the commit, included and skipped files by reason, file categories, languages,
parsed symbols and routes, chunk types and sizes, code-graph edges and timings. Then it
audits the digest against the checkout on disk and checks the chunk invariants.

Index a repository. Start a worker in one terminal:

```bash
cd backend
uv run celery -A app.workers.celery_app worker --loglevel INFO --concurrency 2                  # Linux, macOS
uv run celery -A app.workers.celery_app worker --loglevel INFO --pool threads --concurrency 1   # Windows
```

Then send it a job and follow its progress:

```bash
cd backend
uv run python -m app.cli index https://github.com/fastapi/full-stack-fastapi-template --wait
uv run python -m app.cli index https://github.com/fastapi/full-stack-fastapi-template --wait   # again: nothing changed, nothing re-embedded
uv run python -m app.cli index https://github.com/owner/repo --full --inline                  # full reindex in this process, no worker
```

## Tests

```bash
cd backend
uv run pytest                 # unit tests, plus integration tests for the services that are reachable
uv run pytest -m network      # live checks against github.com (git protocol, no API quota)
uv run pytest -m slow         # loads the real embedding model
uv run ruff check .
```

Integration tests use `TEST_DATABASE_URL`, by default
`postgresql+asyncpg://repomind:repomind@127.0.0.1:5432/repomind_test`, and are skipped
when it can't be reached. Vector-store and pipeline tests run twice: against Qdrant's
in-memory mode, and against the server at `TEST_QDRANT_URL` (default
`http://127.0.0.1:6333`) when it is reachable, in collections they delete afterwards.
Tests use a deterministic stand-in for the embedding model, and an in-process Redis.

## Layout

```
backend/
  app/
    core/         settings, logging, error types, Redis client
    database/     SQLAlchemy models, session factory, queries for repositories and jobs
    embeddings/   embedding service: providers, token window, batching, retries, cache
    ingestion/    GitHub client, safe checkout, GitIngest adapter, languages, parser,
                  chunker, chunk metadata, code graph, registration, indexing pipeline
    vectorstore/  Qdrant store, BM25 sparse encoder
    workers/      Celery app, indexing task, job dispatch
    cli.py        admin CLI (preview, index)
  alembic/        migrations
  tests/          unit/ and integration/
docs/             design notes per pipeline
scripts/          infrastructure helpers
```
