"""Hybrid, structure-aware chunking.

Per file:

- **Code with a tree-sitter grammar.** One ``file`` chunk when the whole file fits the
  target size. Otherwise one chunk per top-level definition, with small neighbours packed
  together up to the target. A class over the maximum becomes ``class`` chunks for its own
  code (signature, docstring, fields) plus ``method`` chunks. A single definition over the
  maximum is split by a line-aligned sliding window inside its own boundaries
  (``function_part``). Code between definitions (imports, constants, scripts) becomes
  ``module`` chunks.
- **Markdown, reStructuredText, AsciiDoc.** ``section`` chunks per heading (headings inside
  code fences are ignored), small sections packed, large ones windowed.
- **Everything else** (configuration, infrastructure, other languages, notebooks). One
  ``file`` chunk up to the maximum, otherwise ``window`` chunks that prefer to break at
  blank lines and top-level keys.

Invariants (tested): a chunk's text is exactly lines ``start_line..end_line`` of the file;
every non-blank line is in at least one chunk; a chunk is at most ``max_tokens`` unless it is
a single line; definitions are never split while a syntax boundary is available.
"""

from __future__ import annotations

import functools
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

import tiktoken

from app.core.config import ChunkingSettings
from app.ingestion.parser import ParsedFile, Symbol, SymbolKind


class ChunkType(StrEnum):
    FILE = "file"
    MODULE = "module"
    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    FUNCTION_PART = "function_part"
    SECTION = "section"
    WINDOW = "window"
    REPOSITORY_OVERVIEW = "repository_overview"


_SYMBOL_CHUNK_TYPES: dict[SymbolKind, ChunkType] = {
    SymbolKind.FUNCTION: ChunkType.FUNCTION,
    SymbolKind.METHOD: ChunkType.METHOD,
}
_DOC_LANGUAGES = frozenset({"markdown", "rst", "asciidoc"})


@dataclass(frozen=True, slots=True)
class Chunk:
    file_path: str
    chunk_index: int
    chunk_type: ChunkType
    start_line: int  # 1-based
    end_line: int  # 1-based, inclusive
    text: str
    token_count: int
    content_hash: str  # sha256 of text
    symbol_name: str | None = None  # qualified name of the chunk's single definition
    symbol_kind: str | None = None
    parent_symbol: str | None = None
    symbols: tuple[str, ...] = ()  # every definition the chunk contains
    signature: str | None = None  # declaration header, for context on methods and function parts
    heading_path: tuple[str, ...] = ()  # documentation sections


@functools.lru_cache(maxsize=4)
def _encoding(name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(name)


class TokenCounter:
    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding = _encoding(encoding_name)

    def count(self, text: str) -> int:
        # encode_ordinary: "<|endoftext|>" in source code is plain text, not a special token.
        return len(self._encoding.encode_ordinary(text))


# --- internal working types ---------------------------------------------------------

@dataclass(slots=True)
class _Span:
    """A contiguous line range on its way to becoming a chunk."""

    start: int
    end: int
    chunk_type: ChunkType
    symbol: Symbol | None = None  # the definition this span is (None for module code)
    owner: Symbol | None = None  # enclosing class when inside a split class
    heading_path: tuple[str, ...] = ()
    contains: list[Symbol] = field(default_factory=list)


class Chunker:
    def __init__(self, settings: ChunkingSettings) -> None:
        self._target = settings.target_tokens
        self._max = settings.max_tokens
        self._overlap = settings.overlap_tokens
        # Units below ``small`` tokens are tiny: they're packed with their neighbours, and
        # packs stay under half the target so they fit small embedding windows.
        self._small = max(32, settings.target_tokens // 8)
        self._pack_limit = max(self._small, settings.target_tokens // 2)
        self._tokens = TokenCounter(settings.tokenizer)

    @property
    def token_counter(self) -> TokenCounter:
        return self._tokens

    def chunk_file(self, path: str, text: str, language: str, parsed: ParsedFile | None) -> list[Chunk]:
        lines = text.split("\n")
        if text.endswith("\n"):
            lines.pop()
        if not any(line.strip() for line in lines):
            return []
        doc = _Document(lines, [self._tokens.count(line + "\n") for line in lines])
        total = sum(doc.line_tokens)

        if parsed is not None and parsed.supported:
            spans = self._code_spans(doc, parsed, total)
        elif language in _DOC_LANGUAGES and total > self._target:
            spans = self._section_spans(doc, language)
        elif total <= self._max:
            spans = [_Span(*doc.trim(1, doc.size), ChunkType.FILE)]
        else:
            spans = self._windows(doc, 1, len(lines), ChunkType.WINDOW, prefer=_config_break(language))
        return self._finalize(path, doc, spans, parsed)

    # --- code ------------------------------------------------------------------------
    def _code_spans(self, doc: _Document, parsed: ParsedFile, total: int) -> list[_Span]:
        if total <= self._target:
            return [_Span(*doc.trim(1, doc.size), ChunkType.FILE, contains=list(parsed.symbols))]
        index = {id(symbol): i for i, symbol in enumerate(parsed.symbols)}
        return self._scope(doc, parsed, index, 1, doc.size, parsed.top_level(), owner=None)

    def _scope(
        self,
        doc: _Document,
        parsed: ParsedFile,
        index: dict[int, int],
        first: int,
        last: int,
        symbols: list[Symbol],
        owner: Symbol | None,
    ) -> list[_Span]:
        """Spans for lines first..last, whose direct definitions are ``symbols``."""
        spans: list[_Span] = []
        pending: list[_Span] = []
        gap_type = ChunkType.CLASS if owner is not None else ChunkType.MODULE

        def flush() -> None:
            spans.extend(self._pack(doc, pending, owner))
            pending.clear()

        def add_gap(start: int, end: int) -> None:
            start, end = doc.trim(start, end)
            if start > end:
                return
            target = pending[-1] if pending else (spans[-1] if spans else None)
            if (target is not None and doc.is_closing_punctuation(start, end)
                    and doc.tokens(target.start, end) <= self._max):
                target.end = max(target.end, end)  # a lone "}" or ")" belongs to what it closes
                return
            if doc.tokens(start, end) > self._max:
                flush()
                spans.extend(self._windows(doc, start, end, gap_type, owner=owner, symbol=owner))
            else:
                # The class's own code (header, docstring, fields) counts as containing the class.
                pending.append(_Span(start, end, gap_type, symbol=owner, owner=owner,
                                     contains=[owner] if owner is not None else []))

        cursor = first
        for symbol in sorted(symbols, key=lambda s: s.start_line):
            start = max(symbol.start_line, cursor)
            end = min(symbol.end_line, last)
            if start > end:
                continue  # malformed or overlapping range from error recovery
            if start > cursor:
                add_gap(cursor, start - 1)
            members = parsed.members(index[id(symbol)])
            contains = [symbol, *_descendants(parsed, index, symbol)]
            tokens = doc.tokens(start, end)
            if members and tokens > self._target:
                # A class is divisible: split it into its own code and its methods.
                flush()
                spans.extend(self._scope(doc, parsed, index, start, end, members, owner=symbol))
            elif tokens <= self._max:
                pending.append(_Span(start, end, _chunk_type_for(symbol), symbol=symbol, owner=owner,
                                     contains=contains))
            else:
                flush()
                part_type = ChunkType.FUNCTION_PART if symbol.kind in {
                    SymbolKind.FUNCTION, SymbolKind.METHOD} else _chunk_type_for(symbol)
                spans.extend(self._windows(doc, start, end, part_type, owner=owner, symbol=symbol))
            cursor = end + 1
        if cursor <= last:
            add_gap(cursor, last)
        flush()
        return spans

    def _pack(self, doc: _Document, units: list[_Span], owner: Symbol | None) -> list[_Span]:
        """Group consecutive units into chunks.

        Every definition of at least ``small`` tokens is its own chunk: one function per
        chunk keeps embeddings focused and gives citations a symbol. Only tiny units are
        packed together (up to the target). Small module code joins the definition next to
        it (``export default X`` after a component, a few imports before the first function)
        when the result fits the maximum.
        """
        groups: list[list[_Span]] = []
        solo: list[bool] = []  # True: a standalone unit that tiny neighbours may join

        def size_with(group: list[_Span], unit: _Span) -> int:
            return doc.tokens(group[0].start, unit.end)

        for unit in units:
            tokens = doc.tokens(unit.start, unit.end)
            is_definition = _is_definition(unit, owner)
            last = groups[-1] if groups else None
            last_has_definitions = last is not None and any(_is_definition(u, owner) for u in last)
            if tokens >= self._small:
                if (is_definition and last is not None and not solo[-1] and not last_has_definitions
                        and size_with(last, unit) <= self._max):
                    last.append(unit)  # tiny leading code (imports, a class header) joins this definition
                    solo[-1] = True
                else:
                    groups.append([unit])
                    solo.append(True)
                continue
            if last is not None:
                if not solo[-1] and size_with(last, unit) <= self._pack_limit:
                    last.append(unit)  # tiny units pack together
                    continue
                if solo[-1] and not is_definition and size_with(last, unit) <= self._max:
                    last.append(unit)  # trailing module code joins the unit before it
                    continue
                if solo[-1] and is_definition and not last_has_definitions and \
                        size_with(last, unit) <= self._pack_limit:
                    last.append(unit)  # a tiny definition joins the module code before it
                    continue
            groups.append([unit])
            solo.append(False)
        return [_merge(doc, group, owner) for group in groups]

    # --- documentation -------------------------------------------------------------
    def _section_spans(self, doc: _Document, language: str) -> list[_Span]:
        headings = _find_headings(doc.lines, language)
        sections: list[_Span] = []
        starts = [line for line, _level, _title in headings]
        if not starts or starts[0] > 1:
            starts_with_preamble = [(1, 0, "")]
        else:
            starts_with_preamble = []
        stack: list[tuple[int, str]] = []
        entries = starts_with_preamble + headings
        for i, (line, level, title) in enumerate(entries):
            end = entries[i + 1][0] - 1 if i + 1 < len(entries) else doc.size
            if level:
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
            start, end = doc.trim(line, end)
            if start <= end:
                sections.append(_Span(start, end, ChunkType.SECTION, heading_path=tuple(t for _l, t in stack)))

        # Substantial sections stand alone. A tiny subsection joins its parent section, tiny
        # sibling sections pack together, and a tiny parent (a title and intro) joins its first child.
        spans: list[_Span] = []
        groups: list[list[_Span]] = []
        solo: list[bool] = []
        anchors: list[tuple[str, ...]] = []  # heading path that tiny subsections may join
        for section in sections:
            tokens = doc.tokens(section.start, section.end)
            if tokens > self._max:
                spans.extend(_merge_sections(g) for g in groups)
                groups, solo, anchors = [], [], []
                for window in self._windows(doc, section.start, section.end, ChunkType.SECTION):
                    window.heading_path = section.heading_path
                    spans.append(window)
                continue
            if groups:
                combined = doc.tokens(groups[-1][0].start, section.end)
                nested = _is_subsection(section.heading_path, anchors[-1])
                if tokens < self._small and (
                    (solo[-1] and nested and combined <= self._max)
                    or (not solo[-1] and combined <= self._pack_limit)
                ):
                    groups[-1].append(section)
                    continue
                if (tokens >= self._small and not solo[-1] and len(groups[-1]) == 1 and nested
                        and combined <= self._max):
                    groups[-1].append(section)  # a tiny parent (title and intro) joins its first child
                    solo[-1] = True
                    # Later tiny children of the same parent may join too, unless the parent is the
                    # document title: every section is under that one.
                    if len(anchors[-1]) < 2:
                        anchors[-1] = section.heading_path
                    continue
            groups.append([section])
            solo.append(tokens >= self._small)
            anchors.append(section.heading_path)
        spans.extend(_merge_sections(g) for g in groups)
        return spans

    # --- sliding windows -----------------------------------------------------------
    def _windows(
        self,
        doc: _Document,
        first: int,
        last: int,
        chunk_type: ChunkType,
        *,
        owner: Symbol | None = None,
        symbol: Symbol | None = None,
        prefer: _BreakRule | None = None,
    ) -> list[_Span]:
        """Line-aligned windows of about ``target`` tokens overlapping by about ``overlap``.

        A window ends early at a preferred break (a blank line, or a top-level key in
        configuration) when one falls in its second half.
        """
        prefer = prefer or _blank_line_break
        spans: list[_Span] = []
        start = first
        while start <= last:
            start, _ = doc.trim(start, last)
            if start > last:
                break
            end, used = start, doc.line_tokens[start - 1]
            while end < last and used + doc.line_tokens[end] <= self._target:
                end += 1
                used += doc.line_tokens[end - 1]
            if end < last:
                for candidate in range(end, start + (end - start) // 2, -1):
                    if prefer(doc.lines, candidate):  # candidate: last line kept in this window
                        end = candidate
                        break
            _, trimmed_end = doc.trim(start, end)
            spans.append(_Span(start, max(start, trimmed_end), chunk_type, symbol=symbol, owner=owner,
                               contains=[symbol] if symbol else []))
            if end >= last:
                break
            next_start, overlap = end + 1, 0
            while next_start - 1 > start and overlap + doc.line_tokens[next_start - 2] <= self._overlap:
                next_start -= 1
                overlap += doc.line_tokens[next_start - 1]
            start = next_start
        return spans

    # --- output --------------------------------------------------------------------
    def _finalize(self, path: str, doc: _Document, spans: list[_Span], parsed: ParsedFile | None) -> list[Chunk]:
        chunks: list[Chunk] = []
        top_level = parsed.top_level() if parsed is not None and parsed.supported else []
        for i, span in enumerate(spans):
            text = "\n".join(doc.lines[span.start - 1:span.end])
            symbol = span.symbol
            if span.chunk_type == ChunkType.FILE and len(top_level) == 1:
                symbol = top_level[0]
            names = tuple(dict.fromkeys(s.qualified_name for s in span.contains))
            parent = symbol.parent if symbol is not None else (span.owner.qualified_name if span.owner else None)
            chunks.append(
                Chunk(
                    file_path=path,
                    chunk_index=i,
                    chunk_type=span.chunk_type,
                    start_line=span.start,
                    end_line=span.end,
                    text=text,
                    token_count=self._tokens.count(text),
                    content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    symbol_name=symbol.qualified_name if symbol is not None else None,
                    symbol_kind=str(symbol.kind) if symbol is not None else None,
                    parent_symbol=parent,
                    symbols=names,
                    signature=symbol.signature if symbol is not None else None,
                    heading_path=span.heading_path,
                )
            )
        return chunks


# --- helpers -------------------------------------------------------------------------

class _Document:
    def __init__(self, lines: list[str], line_tokens: list[int]) -> None:
        self.lines = lines
        self.line_tokens = line_tokens
        self.size = len(lines)
        self._prefix = [0]
        for count in line_tokens:
            self._prefix.append(self._prefix[-1] + count)

    def tokens(self, start: int, end: int) -> int:
        return self._prefix[end] - self._prefix[start - 1]

    def trim(self, start: int, end: int) -> tuple[int, int]:
        while start <= end and not self.lines[start - 1].strip():
            start += 1
        while end >= start and not self.lines[end - 1].strip():
            end -= 1
        return start, end

    def is_closing_punctuation(self, start: int, end: int) -> bool:
        return all(_CLOSING_RE.fullmatch(self.lines[i - 1].strip()) for i in range(start, end + 1)
                   if self.lines[i - 1].strip())


_CLOSING_RE = re.compile(r"[\]\)\}]+[;,]?|end|fi|done|esac")

# Decides whether a window may end after a given 1-based line.
_BreakRule = Callable[[list[str], int], bool]


def _blank_line_break(lines: list[str], line: int) -> bool:
    """Break after ``line`` when the next line is blank."""
    return line < len(lines) and not lines[line].strip()


def _config_break(language: str) -> _BreakRule:
    """Break before top-level keys (YAML, TOML, INI sections) as well as at blank lines."""

    def rule(lines: list[str], line: int) -> bool:
        if _blank_line_break(lines, line):
            return True
        if line >= len(lines):
            return False
        following = lines[line]
        if language in {"yaml"}:
            return bool(following) and not following[0].isspace() and not following.startswith(("-", "#"))
        if language in {"toml", "ini"}:
            return following.startswith("[")
        return False

    return rule


def _chunk_type_for(symbol: Symbol) -> ChunkType:
    return _SYMBOL_CHUNK_TYPES.get(symbol.kind, ChunkType.CLASS)


def _descendants(parsed: ParsedFile, index: dict[int, int], symbol: Symbol) -> list[Symbol]:
    found: list[Symbol] = []
    queue = [index[id(symbol)]]
    while queue:
        current = queue.pop()
        for i, candidate in enumerate(parsed.symbols):
            if candidate.container == current:
                found.append(candidate)
                queue.append(i)
    return found


def _is_definition(span: _Span, owner: Symbol | None) -> bool:
    return span.symbol is not None and span.symbol is not owner


def _merge(doc: _Document, group: list[_Span], owner: Symbol | None) -> _Span:
    """One span for a group. It takes the type and symbol of a definition that makes up at
    least half of it; otherwise it's the class's code, or several tiny definitions."""
    if len(group) == 1:
        return group[0]
    definitions = [g for g in group if _is_definition(g, owner)]
    contains = [s for g in group for s in g.contains]
    merged = _Span(group[0].start, group[-1].end, ChunkType.MODULE, owner=owner, contains=contains)
    total = doc.tokens(merged.start, merged.end)
    primary = max(definitions, key=lambda g: doc.tokens(g.start, g.end), default=None)
    if primary is not None and doc.tokens(primary.start, primary.end) * 2 >= total:
        merged.chunk_type, merged.symbol = primary.chunk_type, primary.symbol
    elif owner is not None and any(g.symbol is owner for g in group):
        merged.chunk_type, merged.symbol = ChunkType.CLASS, owner
    elif (definitions and len({d.chunk_type for d in definitions}) == 1
          and sum(doc.tokens(d.start, d.end) for d in definitions) * 2 >= total):
        merged.chunk_type = definitions[0].chunk_type  # several tiny definitions: no single symbol_name
    return merged


def _is_subsection(path: tuple[str, ...], parent: tuple[str, ...]) -> bool:
    return bool(parent) and len(path) > len(parent) and path[: len(parent)] == parent


def _merge_sections(group: list[_Span]) -> _Span:
    if len(group) == 1:
        return group[0]
    paths = [s.heading_path for s in group]
    common: list[str] = []
    for parts in zip(*paths, strict=False):
        if len(set(parts)) != 1:
            break
        common.append(parts[0])
    return replace(group[0], end=group[-1].end, heading_path=tuple(common) or group[0].heading_path)


_ATX_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
_SETEXT_RE = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_RST_UNDERLINE_RE = re.compile(r"^([=\-~^\"'`#*+:._])\1{2,}\s*$")
_ADOC_RE = re.compile(r"^(={1,6})[ \t]+(.+?)[ \t]*$")


def _find_headings(lines: list[str], language: str) -> list[tuple[int, int, str]]:
    """(1-based line, level, title) for each heading outside code fences."""
    headings: list[tuple[int, int, str]] = []
    fence: str | None = None
    rst_levels: dict[str, int] = {}
    for i, line in enumerate(lines):
        fence_match = _FENCE_RE.match(line)
        if fence is not None:
            if fence_match and fence_match.group(1)[0] == fence[0] and len(fence_match.group(1)) >= len(fence):
                fence = None
            continue
        if fence_match and language in {"markdown", "asciidoc"}:
            fence = fence_match.group(1)
            continue
        if language == "markdown":
            atx = _ATX_RE.match(line)
            if atx:
                headings.append((i + 1, len(atx.group(1)), (atx.group(2) or "").strip()))
                continue
            previous = lines[i - 1] if i > 0 else ""
            if (i > 0 and _SETEXT_RE.match(line) and previous.strip() and not previous.startswith((" " * 4, "\t"))
                    and not _ATX_RE.match(previous) and not previous.lstrip().startswith(("-", "*", ">", "|"))
                    and (not headings or headings[-1][0] != i)):
                headings.append((i, 1 if line.strip()[0] == "=" else 2, previous.strip()))
        elif language == "rst":
            previous = lines[i - 1] if i > 0 else ""
            if (i > 0 and _RST_UNDERLINE_RE.match(line) and previous.strip() and not previous[0].isspace()
                    and len(line.strip()) >= len(previous.strip()) and not _RST_UNDERLINE_RE.match(previous)):
                char = line.strip()[0]
                level = rst_levels.setdefault(char, len(rst_levels) + 1)
                headings.append((i, level, previous.strip()))
        elif language == "asciidoc":
            heading = _ADOC_RE.match(line)
            if heading:
                headings.append((i + 1, len(heading.group(1)), heading.group(2)))
    # A setext/RST heading starts on its title line, which may already be inside a previous section.
    headings.sort()
    return headings
