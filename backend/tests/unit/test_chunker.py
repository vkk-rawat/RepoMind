"""Hybrid chunking: invariants on every input, plus the behaviour of each strategy."""

from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import pytest
from pydantic import ValidationError

import app
from app.core.config import ChunkingSettings
from app.ingestion.chunker import Chunk, Chunker, ChunkType, TokenCounter, _find_headings
from app.ingestion.languages import classify_file, detect_language
from app.ingestion.parser import parse_source
from tests.unit.test_parser import GO, JAVA, JAVASCRIPT, PYTHON, RUST, TYPESCRIPT

# target 120, max 200: small units are < 32 tokens, packs stay within 60.
SMALL = ChunkingSettings(_env_file=None, target_tokens=120, max_tokens=200, overlap_tokens=20)
TINY = ChunkingSettings(_env_file=None, target_tokens=60, max_tokens=90, overlap_tokens=10)
COUNTER = TokenCounter()


def chunk(text: str, path: str = "src/module.py", settings: ChunkingSettings = SMALL) -> list[Chunk]:
    language = detect_language(path)
    parsed = parse_source(text, language)
    chunks = Chunker(settings).chunk_file(path, text, language, parsed)
    assert_invariants(text, chunks, settings)
    return chunks


def assert_invariants(text: str, chunks: list[Chunk], settings: ChunkingSettings) -> None:
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    covered: set[int] = set()
    for i, item in enumerate(chunks):
        assert item.chunk_index == i
        assert 1 <= item.start_line <= item.end_line <= len(lines)
        assert item.text == "\n".join(lines[item.start_line - 1:item.end_line]), "text must equal its lines"
        assert lines[item.start_line - 1].strip() and lines[item.end_line - 1].strip(), "chunks are trimmed"
        assert item.content_hash == hashlib.sha256(item.text.encode()).hexdigest()
        assert item.token_count == COUNTER.count(item.text)
        assert item.token_count <= settings.max_tokens or item.start_line == item.end_line, item
        covered.update(range(item.start_line, item.end_line + 1))
    missing = [n for n, line in enumerate(lines, start=1) if line.strip() and n not in covered]
    assert not missing, f"uncovered lines {missing}"
    assert [c.start_line for c in chunks] == sorted(c.start_line for c in chunks)


def containing(chunks: list[Chunk], start: int, end: int) -> list[Chunk]:
    return [c for c in chunks if c.start_line <= start and end <= c.end_line]


def py_function(name: str, steps: int, decorator: str | None = None) -> str:
    lines = [decorator] if decorator else []
    lines += [f"def {name}(value):", f'    """Compute {name}."""']
    lines += [f"    value = value * {i} + {i + 1}  # step {i} of {name}" for i in range(steps)]
    lines.append("    return value")
    return "\n".join(lines)


def words(count: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{i}" for i in range(count))


# --- code ------------------------------------------------------------------------------

def test_small_file_is_one_chunk_with_all_symbols() -> None:
    text = "import os\n\n\ndef main():\n    return os.getcwd()\n\n\nclass Config:\n    debug = False\n"
    [only] = chunk(text)
    assert (only.chunk_type, only.start_line, only.end_line) == (ChunkType.FILE, 1, 9)
    assert only.symbols == ("main", "Config")
    assert only.symbol_name is None  # two top-level definitions


def test_small_file_with_one_definition_takes_its_symbol() -> None:
    [only] = chunk("\n\n" + py_function("compute", 2) + "\n\n\n")
    assert (only.start_line, only.end_line) == (3, 7)  # leading and trailing blank lines trimmed
    assert (only.symbol_name, only.symbol_kind) == ("compute", "function")
    assert only.signature == "def compute(value):"


def test_each_substantial_function_is_its_own_chunk() -> None:
    functions = [py_function(f"step_{i}", 4, decorator="@register" if i == 1 else None) for i in range(4)]
    text = "\n\n\n".join(functions) + "\n"
    chunks = chunk(text)
    parsed = parse_source(text, "python")
    assert [c.chunk_type for c in chunks] == [ChunkType.FUNCTION] * 4
    for item, definition in zip(chunks, parsed.top_level(), strict=True):
        assert (item.start_line, item.end_line) == (definition.start_line, definition.end_line)
        assert item.symbol_name == definition.qualified_name
    assert chunks[1].text.startswith("@register\ndef step_1")


def test_definitions_are_never_split_when_they_fit() -> None:
    text = "\n\n\n".join(py_function(f"f{i}", steps) for i, steps in enumerate([1, 6, 2, 9, 1, 1, 3])) + "\n"
    chunks = chunk(text)
    for definition in parse_source(text, "python").symbols:
        assert containing(chunks, definition.start_line, definition.end_line), definition.qualified_name


def test_tiny_definitions_are_packed() -> None:
    tiny = [f"def tiny_{i}():\n    return {i}" for i in range(8)]
    text = "\n\n\n".join([*tiny, py_function("big", 6)]) + "\n"
    chunks = chunk(text)
    packed = [c for c in chunks if len(c.symbols) > 1]
    assert packed, "tiny functions should share chunks"
    for item in packed:
        assert item.token_count <= 60  # packs stay within half the target
        assert item.chunk_type == ChunkType.FUNCTION
        assert item.symbol_name is None  # several definitions: no single symbol
    assert chunks[-1].symbol_name == "big"
    assert sum(len(c.symbols) for c in chunks) == 9


def test_leading_imports_join_the_first_definition() -> None:
    text = "import os\nimport sys\n\n\n" + py_function("first", 4) + "\n\n\n" + py_function("second", 4) + "\n"
    first = chunk(text)[0]
    assert first.start_line == 1
    assert (first.chunk_type, first.symbol_name) == (ChunkType.FUNCTION, "first")


def test_trailing_module_code_joins_the_definition_before_it() -> None:
    body = "\n".join(f"  const value{i} = compute(props.input, {i});" for i in range(10))
    text = (f"export function Panel(props) {{\n{body}\n  return value0;\n}}\n\n"
            f"export function Other(props) {{\n{body}\n  return value1;\n}}\n\nexport default Panel;\n")
    chunks = chunk(text, "src/panel.js")
    assert chunks[-1].symbol_name == "Other"
    assert chunks[-1].text.endswith("export default Panel;")


def test_large_class_splits_into_class_code_and_methods() -> None:
    header = ('class Service(Base):\n    """Coordinates the work.\n\n    ' + words(30) + '\n    """\n\n'
              "    timeout = 5\n    retries = 3\n")
    methods = "\n\n".join(
        "    " + py_function(name, 4).replace("\n", "\n    ").replace("(value)", "(self, value)")
        for name in ("start", "stop", "status")
    )
    text = header + "\n" + methods + "\n"
    chunks = chunk(text)
    assert chunks[0].chunk_type == ChunkType.CLASS
    assert (chunks[0].symbol_name, chunks[0].symbols) == ("Service", ("Service",))
    assert "timeout = 5" in chunks[0].text
    method_chunks = chunks[1:]
    assert [c.symbol_name for c in method_chunks] == ["Service.start", "Service.stop", "Service.status"]
    assert all(c.chunk_type == ChunkType.METHOD and c.parent_symbol == "Service" for c in method_chunks)
    assert method_chunks[0].signature == "def start(self, value):"


def test_tiny_class_header_joins_the_first_method_and_keeps_the_class_name() -> None:
    methods = "\n\n".join(
        "    " + py_function(name, 4).replace("\n", "\n    ").replace("(value)", "(self, value)")
        for name in ("start", "stop")
    )
    chunks = chunk("class Service:\n" + methods + "\n")
    assert chunks[0].start_line == 1
    assert chunks[0].symbol_name == "Service.start"
    assert set(chunks[0].symbols) == {"Service", "Service.start"}


def test_closing_brace_stays_with_the_last_member() -> None:
    method = "\n".join(f"    this.total += this.items[{i}].price * {i};" for i in range(8))
    text = (f"export class Cart {{\n  add() {{\n{method}\n  }}\n\n  remove() {{\n{method}\n  }}\n\n"
            f"  clear() {{\n{method}\n  }}\n}}\n")
    chunks = chunk(text, "src/cart.ts")
    assert all(c.text.strip() not in {"}", "};"} for c in chunks)
    assert chunks[-1].end_line == text.count("\n")
    assert chunks[-1].symbol_name == "Cart.clear"


def test_oversized_function_becomes_overlapping_parts_inside_its_range() -> None:
    text = py_function("huge", 40) + "\n\n\n" + py_function("after", 3) + "\n"
    chunks = chunk(text)
    huge = parse_source(text, "python").symbols[0]
    parts = [c for c in chunks if c.chunk_type == ChunkType.FUNCTION_PART]
    assert len(parts) >= 3
    assert all(p.symbol_name == "huge" and huge.start_line <= p.start_line <= p.end_line <= huge.end_line
               for p in parts)
    assert parts[0].start_line == huge.start_line and parts[-1].end_line == huge.end_line
    lines = text.split("\n")
    for before, after in itertools.pairwise(parts):
        assert after.start_line <= before.end_line + 1  # no gaps
        shared = lines[after.start_line - 1:before.end_line]
        assert sum(COUNTER.count(line + "\n") for line in shared) <= SMALL.overlap_tokens
    assert chunks[-1].symbol_name == "after"


def test_large_module_code_is_windowed() -> None:
    entries = "\n".join(f'    "key_{i}": {{"value": {i}, "label": "entry number {i}"}},' for i in range(60))
    chunks = chunk("SETTINGS = {\n" + entries + "\n}\n")
    assert len(chunks) > 1
    assert {c.chunk_type for c in chunks} == {ChunkType.MODULE}


@pytest.mark.parametrize(("source", "path"), [
    (PYTHON, "app/users.py"), (JAVASCRIPT, "src/server.js"), (TYPESCRIPT, "src/users.controller.ts"),
    (GO, "cmd/server/main.go"), (JAVA, "src/main/java/com/example/UserController.java"), (RUST, "src/lib.rs"),
])
@pytest.mark.parametrize("settings", [SMALL, TINY], ids=["small", "tiny"])
def test_invariants_hold_for_every_language(source: str, path: str, settings: ChunkingSettings) -> None:
    chunks = chunk(source, path, settings)
    for definition in parse_source(source, detect_language(path)).symbols:
        tokens = COUNTER.count("\n".join(source.split("\n")[definition.start_line - 1:definition.end_line]))
        if tokens <= settings.target_tokens:
            assert containing(chunks, definition.start_line, definition.end_line), definition.qualified_name


@pytest.mark.parametrize("settings", [ChunkingSettings(_env_file=None), TINY], ids=["default", "tiny"])
def test_invariants_hold_on_this_repository(settings: ChunkingSettings) -> None:
    for path in sorted(Path(app.__file__).parent.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        chunk(text, path.as_posix(), settings)


def test_chunking_is_deterministic() -> None:
    assert chunk(PYTHON, settings=TINY) == chunk(PYTHON, settings=TINY)


def test_trailing_newline_does_not_change_chunks() -> None:
    assert chunk(JAVA.rstrip("\n"), "A.java") == chunk(JAVA, "A.java")


def test_blank_file_has_no_chunks() -> None:
    assert chunk("\n\n   \n", "src/empty.py") == []
    assert chunk("", "notes.md") == []


# --- documentation ---------------------------------------------------------------------

def test_markdown_sections_follow_headings() -> None:
    text = "\n".join([
        "# Project Title", "", "A short intro.", "",
        "## Installation", "", words(40, "install"), "", "```bash", "# not a heading", "pip install project", "```",
        "", "### Optional extras", "", "Tiny.", "",
        "## Usage", "", words(40, "usage"), "",
        "Setext Heading", "--------------", "", words(40, "setext"), "",
    ])
    chunks = chunk(text, "docs/guide.md")
    assert [c.chunk_type for c in chunks] == [ChunkType.SECTION] * 3
    first, usage, setext = chunks
    # The tiny title section joins its first child, and a tiny subsection joins its parent.
    assert first.start_line == 1 and first.end_line == text.split("\n").index("Tiny.") + 1
    assert "# not a heading" in first.text
    assert first.heading_path == ("Project Title",)
    assert usage.heading_path == ("Project Title", "Usage")
    assert setext.heading_path == ("Project Title", "Setext Heading")


def test_tiny_sibling_sections_pack_together() -> None:
    sections = [f"## Option {i}\n\nShort text {i}." for i in range(12)]
    chunks = chunk("# Options\n\n" + "\n\n".join(sections) + "\n", "docs/options.md")
    assert len(chunks) < 12
    assert all(c.chunk_type == ChunkType.SECTION for c in chunks)


def test_oversized_section_is_windowed_with_its_heading_path() -> None:
    paragraphs = "\n\n".join(words(25, f"p{i}x") for i in range(12))
    chunks = chunk("# Guide\n\n## Reference\n\n" + paragraphs + "\n", "docs/reference.md")
    windows = [c for c in chunks if c.heading_path == ("Guide", "Reference")]
    assert len(windows) >= 3
    assert all(c.chunk_type == ChunkType.SECTION for c in windows)


def test_heading_detection() -> None:
    markdown = ["Title", "=====", "", "- item", "---", "", "```", "# fenced", "```", "## Real ##",
                "~~~", "# also fenced", "~~~", "#### Deep"]
    assert _find_headings(markdown, "markdown") == [(1, 1, "Title"), (10, 2, "Real"), (14, 4, "Deep")]
    rst = ["Title", "=====", "", "Section", "-------", "", "text", "", "Another", "-------"]
    assert _find_headings(rst, "rst") == [(1, 1, "Title"), (4, 2, "Section"), (9, 2, "Another")]
    assert _find_headings(["= Book", "", "== Chapter", "----", "== Next"], "asciidoc") == [
        (1, 1, "Book"), (3, 2, "Chapter"), (5, 2, "Next")]


def test_markdown_outside_the_docs_category_is_sectioned_too() -> None:
    path = "deploy/README.md"
    assert classify_file(path) == "infra"
    text = "# Tool\n\n" + "\n\n".join(f"## Part {i}\n\n{words(40, f'r{i}x')}" for i in range(4)) + "\n"
    chunks = chunk(text, path)
    assert len(chunks) == 4
    assert all(c.chunk_type == ChunkType.SECTION for c in chunks)


# --- configuration and other files -----------------------------------------------------

def test_config_windows_break_at_top_level_keys() -> None:
    blocks = [
        f"service_{i}:\n  image: example/service-{i}:latest\n  environment:\n    - KEY_{i}=value-{i}\n"
        f"    - OTHER_{i}=other-{i}"
        for i in range(30)
    ]
    text = "\n".join(blocks) + "\n"
    chunks = chunk(text, "deploy/services.yaml")
    assert len(chunks) > 1
    assert {c.chunk_type for c in chunks} == {ChunkType.WINDOW}
    lines = text.split("\n")
    for item in chunks[:-1]:
        following = lines[item.end_line]
        assert following.startswith("service_"), (item.end_line, following)


def test_unsupported_language_uses_windows() -> None:
    statements = "\n".join(f'local value_{i} = compute({i}, "entry number {i}")' for i in range(80))
    assert detect_language("scripts/seed.lua") == "lua"
    chunks = Chunker(SMALL).chunk_file("scripts/seed.lua", statements, "lua", parse_source(statements, "lua"))
    assert_invariants(statements, chunks, SMALL)
    assert len(chunks) > 1 and {c.chunk_type for c in chunks} == {ChunkType.WINDOW}


def test_single_huge_line_is_one_chunk_over_the_maximum() -> None:
    line = ";".join(f"var v{i}=compute({i},'{i}')" for i in range(400))
    chunks = Chunker(SMALL).chunk_file("static/app.txt", line, "text", None)
    assert_invariants(line, chunks, SMALL)
    assert len(chunks) == 1 and chunks[0].token_count > SMALL.max_tokens


def test_config_file_within_the_maximum_is_one_chunk() -> None:
    text = "\n".join(f"KEY_{i}=value" for i in range(20)) + "\n"
    [only] = chunk(text, "config/app.env")
    assert only.chunk_type == ChunkType.FILE


# --- settings -----------------------------------------------------------------------------

def test_chunk_settings_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        ChunkingSettings(_env_file=None, target_tokens=800, max_tokens=600)
    with pytest.raises(ValidationError):
        ChunkingSettings(_env_file=None, target_tokens=100, overlap_tokens=100)
    monkeypatch.setenv("CHUNK_TARGET_TOKENS", "500")
    monkeypatch.setenv("CHUNK_MAX_TOKENS", "700")
    settings = ChunkingSettings(_env_file=None)
    assert (settings.target_tokens, settings.max_tokens, settings.overlap_tokens) == (500, 700, 100)
