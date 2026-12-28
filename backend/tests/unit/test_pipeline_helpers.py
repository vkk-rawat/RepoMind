from __future__ import annotations

from datetime import UTC, datetime

from app.ingestion.chunker import Chunk, ChunkType
from app.ingestion.gitingest_service import SourceFile, content_hash
from app.ingestion.languages import FileCategory
from app.ingestion.metadata import RepositoryContext, build_chunk_metadata
from app.ingestion.pipeline import _find_readme, dense_text, diff_files, sparse_terms

CONTEXT = RepositoryContext("repo-1", "acme", "shop", "main", "a" * 40)


def metadata(chunk_type: ChunkType = ChunkType.METHOD, **chunk_fields: object):
    chunk = Chunk(
        file_path="src/auth/service.py", chunk_index=0, chunk_type=chunk_type, start_line=10, end_line=20,
        text="return user", token_count=2, content_hash="0" * 64, **chunk_fields,
    )
    return build_chunk_metadata(CONTEXT, chunk, language="python", category=FileCategory.SOURCE, tags=set(),
                                line_numbers_exact=True, indexed_at=datetime.now(UTC))


def test_diff_files_compares_content_hashes() -> None:
    diff = diff_files({"a": "1", "b": "2", "c": "3"}, {"a": "1", "b": "old", "d": "4"})
    assert (diff.added, diff.modified, diff.deleted, diff.unchanged) == (["c"], ["b"], ["d"], ["a"])
    assert diff.counts() == {"added": 1, "modified": 1, "deleted": 1, "unchanged": 1}


def test_dense_text_places_the_chunk() -> None:
    meta = metadata(symbol_name="AuthService.login", symbol_kind="method", signature="def login(self, name):")
    assert dense_text(meta, "return user") == "src/auth/service.py (python)\nmethod AuthService.login\n\nreturn user"


def test_dense_text_repeats_the_signature_for_function_parts() -> None:
    meta = metadata(ChunkType.FUNCTION_PART, symbol_name="login", symbol_kind="function", signature="def login():")
    assert dense_text(meta, "x = 1").splitlines()[:3] == ["src/auth/service.py (python)", "function login",
                                                          "def login():"]


def test_dense_text_uses_headings_for_documentation() -> None:
    meta = metadata(ChunkType.SECTION, heading_path=("Setup", "Install"))
    assert dense_text(meta, "pip install").splitlines()[1] == "Setup > Install"


def test_sparse_terms_cover_path_symbol_and_headings() -> None:
    meta = metadata(symbol_name="AuthService.login", heading_path=("Usage",))
    terms = sparse_terms(meta)
    assert {"src", "auth", "service", "py", "authservice", "login", "usage"} <= set(terms)


def source(path: str) -> SourceFile:
    return SourceFile(path=path, text="x", size_bytes=1, line_count=1, content_hash=content_hash("x"))


def test_readme_is_found_at_the_indexed_root_markdown_first() -> None:
    files = [source("docs/README.md"), source("README.rst"), source("README.md"), source("src/readme.txt")]
    assert _find_readme(files, "").path == "README.md"
    assert _find_readme(files, "docs").path == "docs/README.md"
    assert _find_readme([source("src/main.py")], "") is None
