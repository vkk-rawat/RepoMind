"""Chunk metadata: every field the spec requires, deterministic IDs, JSON-safe payloads."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

from app.core.config import ChunkingSettings
from app.ingestion.chunker import Chunker, ChunkType
from app.ingestion.languages import FileCategory
from app.ingestion.metadata import ChunkMetadata, RepositoryContext, build_chunk_metadata, chunk_id, dir_prefixes
from app.ingestion.parser import parse_source

# The metadata fields the specification lists for every chunk.
SPEC_FIELDS = {
    "repository_id", "repository_owner", "repository_name", "branch", "commit_sha", "file_path", "file_extension",
    "programming_language", "chunk_id", "chunk_type", "symbol_name", "start_line", "end_line", "content_hash",
    "indexed_at",
}
CONTEXT = RepositoryContext(repository_id=str(uuid.uuid4()), owner="acme", name="shop", branch="main",
                            commit_sha="a" * 40)
INDEXED_AT = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
SOURCE = "def authenticate_user(name, password):\n    user = load(name)\n    return check(user, password)\n"


def metadata() -> ChunkMetadata:
    parsed = parse_source(SOURCE, "python")
    [chunk] = Chunker(ChunkingSettings(_env_file=None)).chunk_file("src/auth/service.py", SOURCE, "python", parsed)
    return build_chunk_metadata(CONTEXT, chunk, language="python", category=FileCategory.SOURCE,
                                tags={"http_routes", "database"}, line_numbers_exact=True, indexed_at=INDEXED_AT)


def test_payload_has_every_spec_field_with_the_right_values() -> None:
    meta = metadata()
    payload = meta.model_dump(mode="json")
    assert SPEC_FIELDS <= payload.keys()
    assert payload["repository_id"] == CONTEXT.repository_id
    assert (payload["repository_owner"], payload["repository_name"], payload["branch"]) == ("acme", "shop", "main")
    assert payload["commit_sha"] == "a" * 40
    assert (payload["file_path"], payload["file_extension"], payload["programming_language"]) == (
        "src/auth/service.py", ".py", "python")
    assert (payload["chunk_type"], payload["symbol_name"]) == ("file", "authenticate_user")
    assert (payload["start_line"], payload["end_line"]) == (1, 3)
    assert payload["indexed_at"] == "2026-12-22T12:00:00Z"
    assert payload["file_tags"] == ["database", "http_routes"]
    assert payload["dir_prefixes"] == ["src", "src/auth"]
    assert payload["signature"] == "def authenticate_user(name, password):"
    json.dumps(payload)  # storable as a Qdrant payload


def test_payload_round_trips_and_ignores_the_stored_text() -> None:
    meta = metadata()
    stored = {**meta.model_dump(mode="json"), "text": SOURCE}
    restored = ChunkMetadata.model_validate(stored)
    assert restored == meta
    assert restored.chunk_type is ChunkType.FILE


def test_chunk_ids_are_deterministic_uuids() -> None:
    args = (CONTEXT.repository_id, "src/a.py", 1, 10, "f" * 64)
    first = chunk_id(*args)
    assert first == chunk_id(*args)
    assert uuid.UUID(first).version == 5
    for changed in [
        (str(uuid.uuid4()), "src/a.py", 1, 10, "f" * 64),
        (CONTEXT.repository_id, "src/b.py", 1, 10, "f" * 64),
        (CONTEXT.repository_id, "src/a.py", 2, 10, "f" * 64),
        (CONTEXT.repository_id, "src/a.py", 1, 11, "f" * 64),
        (CONTEXT.repository_id, "src/a.py", 1, 10, "e" * 64),
    ]:
        assert chunk_id(*changed) != first
    assert metadata().chunk_id == metadata().chunk_id


def test_dir_prefixes() -> None:
    assert dir_prefixes("backend/app/api/routes/users.py") == [
        "backend", "backend/app", "backend/app/api", "backend/app/api/routes"]
    assert dir_prefixes("README.md") == []
