"""Chunk metadata: the payload stored with every vector.

It holds every field the spec lists (repository, branch, commit, file, language, chunk ID
and type, symbol, line range, content hash, indexing time), plus fields that retrieval
filters on and that citations and the explorer show.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict

from app.ingestion.chunker import Chunk, ChunkType
from app.ingestion.languages import FileCategory, file_extension

# Chunk IDs are UUID5s in this fixed namespace, so the same chunk always gets the same ID.
CHUNK_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "repomind:chunk")


@dataclass(frozen=True, slots=True)
class RepositoryContext:
    """What every chunk from one indexing run shares."""

    repository_id: str
    owner: str
    name: str
    branch: str
    commit_sha: str


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    repository_id: str
    repository_owner: str
    repository_name: str
    branch: str
    commit_sha: str
    file_path: str  # repository-relative POSIX path
    file_extension: str
    programming_language: str
    file_category: FileCategory
    file_tags: list[str]  # "database", "http_routes"
    dir_prefixes: list[str]  # "a", "a/b" for a/b/c.py: path-prefix filters match on these
    chunk_id: str
    chunk_index: int  # position within the file
    chunk_type: ChunkType
    symbol_name: str | None  # qualified name of the chunk's single definition
    symbol_kind: str | None
    parent_symbol: str | None
    symbols: list[str]  # every definition in the chunk
    signature: str | None
    heading_path: list[str]
    start_line: int
    end_line: int
    # False when line numbers refer to converted text (notebooks), not the file on GitHub.
    line_numbers_exact: bool
    token_count: int
    content_hash: str
    indexed_at: datetime


def chunk_id(repository_id: str, file_path: str, start_line: int, end_line: int, content_hash: str) -> str:
    """Deterministic ID: re-indexing an unchanged chunk overwrites the same point."""
    key = "\x1f".join((repository_id, file_path, str(start_line), str(end_line), content_hash))
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, key))


def dir_prefixes(path: str) -> list[str]:
    parents = PurePosixPath(path).parent.parts
    return ["/".join(parents[: i + 1]) for i in range(len(parents))]


def build_chunk_metadata(
    context: RepositoryContext,
    chunk: Chunk,
    *,
    language: str,
    category: FileCategory,
    tags: set[str],
    line_numbers_exact: bool,
    indexed_at: datetime,
) -> ChunkMetadata:
    return ChunkMetadata(
        repository_id=context.repository_id,
        repository_owner=context.owner,
        repository_name=context.name,
        branch=context.branch,
        commit_sha=context.commit_sha,
        file_path=chunk.file_path,
        file_extension=file_extension(chunk.file_path),
        programming_language=language,
        file_category=category,
        file_tags=sorted(tags),
        dir_prefixes=dir_prefixes(chunk.file_path),
        chunk_id=chunk_id(context.repository_id, chunk.file_path, chunk.start_line, chunk.end_line,
                          chunk.content_hash),
        chunk_index=chunk.chunk_index,
        chunk_type=chunk.chunk_type,
        symbol_name=chunk.symbol_name,
        symbol_kind=chunk.symbol_kind,
        parent_symbol=chunk.parent_symbol,
        symbols=list(chunk.symbols),
        signature=chunk.signature,
        heading_path=list(chunk.heading_path),
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        line_numbers_exact=line_numbers_exact,
        token_count=chunk.token_count,
        content_hash=chunk.content_hash,
        indexed_at=indexed_at,
    )
