# RepoMind
A Retrieval-Augmented Generation system for intelligent GitHub repository exploration. Uses GitIngest and LlamaIndex to process codebases into structured documents, generate vector embeddings, and perform semantic code retrieval. Enables natural-language querying of repositories with context aware answers and source-level references.

## Status

RepoMind is being built in ten phases. This README describes only what works today.

| Phase | Scope | State |
|---|---|---|
| 1 | Repository ingestion and GitIngest integration | Done |
| 2 | Syntax-aware parsing and semantic chunking | Done |
| 3 | Embeddings, Qdrant indexing, incremental indexing, background worker | Not started |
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

Nothing is embedded or stored in a vector index yet; that is Phase 3. See
[docs/ingestion-pipeline.md](docs/ingestion-pipeline.md).

## Requirements

- Python 3.11 to 3.13 (developed on 3.12) and [uv](https://docs.astral.sh/uv/)
- git 2.32 or newer (for `GIT_CONFIG_GLOBAL`, which isolates RepoMind from your git config)
- PostgreSQL (developed on 17). Redis and Qdrant join in Phase 3.

Docker is optional. `docker-compose.yml` runs PostgreSQL 17, Redis 8 and Qdrant 1.21 on
localhost for development; the application itself always runs natively.

## Local setup

```bash
# Infrastructure: either Docker...
docker compose up -d

# ...or a native PostgreSQL with this role and these databases:
#   CREATE ROLE repomind LOGIN PASSWORD 'repomind';
#   CREATE DATABASE repomind OWNER repomind;
#   CREATE DATABASE repomind_test OWNER repomind;   -- for integration tests

cd backend
uv sync                      # creates .venv and installs dependencies
cp .env.example .env         # every value has a working local default
uv run alembic upgrade head  # creates the schema
```

Point `DATABASE_URL` in `backend/.env` at your server if it isn't the compose default.
`GITHUB_TOKEN` is optional: without it the GitHub API allows 60 requests per hour.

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

## Tests

```bash
cd backend
uv run pytest                 # unit tests, plus PostgreSQL integration tests when the test DB is reachable
uv run pytest -m network      # live checks against github.com (git protocol, no API quota)
uv run ruff check .
```

Integration tests use `TEST_DATABASE_URL`, by default
`postgresql+asyncpg://repomind:repomind@localhost:5432/repomind_test`; they're skipped when
it can't be reached.

## Layout

```
backend/
  app/
    core/         settings, logging, error types
    database/     SQLAlchemy models and session factory
    ingestion/    GitHub client, safe checkout, GitIngest adapter, languages, parser,
                  chunker, chunk metadata, code graph
    cli.py        admin CLI (preview)
  alembic/        migrations
  tests/          unit/ and integration/
docs/             design notes per pipeline
scripts/          infrastructure helpers
```
