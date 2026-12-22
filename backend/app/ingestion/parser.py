"""Syntax-aware parsing with tree-sitter.

For Python, JavaScript, TypeScript/TSX, Go, Java and Rust this extracts:

- definitions: functions, classes, methods, interfaces, structs, enums, traits, impl
  blocks, type aliases and namespaces, with exact line ranges. A definition's range
  includes the comments, decorators, annotations and attributes directly above it;
- imports, the names each function calls, and base classes or implemented interfaces;
- HTTP route registrations for common frameworks (FastAPI/Flask decorators, Express-style
  ``app.get("/x", h)``, NestJS and Spring annotations, Go muxes, Rocket/Actix attributes,
  axum ``.route``), and a ``database`` tag when a database library is imported.

Other languages get an empty ``ParsedFile`` with ``supported=False`` and are chunked by
line windows. The walk uses per-language node-type tables instead of tree-sitter queries,
so it doesn't depend on query syntax that changes between grammar versions. Everything is
best-effort: tree-sitter recovers from syntax errors, and ``has_errors`` records that it did.
Nothing here executes repository code.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum

import tree_sitter_go
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_rust
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser


class SymbolKind(StrEnum):
    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    INTERFACE = "interface"
    STRUCT = "struct"
    ENUM = "enum"
    TRAIT = "trait"
    IMPL = "impl"
    TYPE = "type"
    MODULE = "module"  # TypeScript namespace, Rust inline mod


# Kinds whose member functions are methods.
_OWNER_KINDS = frozenset({
    SymbolKind.CLASS, SymbolKind.INTERFACE, SymbolKind.STRUCT, SymbolKind.ENUM, SymbolKind.TRAIT, SymbolKind.IMPL,
})
_CALLABLE_KINDS = frozenset({SymbolKind.FUNCTION, SymbolKind.METHOD})


@dataclass(frozen=True, slots=True)
class Symbol:
    name: str
    qualified_name: str  # "Class.method", "Server.Handle" (Go receiver), "NS.f"
    kind: SymbolKind
    start_line: int  # 1-based; includes attached comments, decorators and attributes
    end_line: int  # 1-based, inclusive
    decl_line: int  # line where the declaration itself starts
    signature: str  # declaration header, whitespace-collapsed
    parent: str | None = None  # owning class, receiver type or impl type
    container: int | None = None  # index of the enclosing symbol in ParsedFile.symbols
    bases: tuple[str, ...] = ()
    calls: tuple[str, ...] = ()  # callee expressions such as "crud.get_item" or "self.repo.save"


@dataclass(frozen=True, slots=True)
class Import:
    module: str  # "app.core", "./db", "net/http", "java.util.List", "crate::db"
    names: tuple[str, ...] = ()
    alias: str | None = None
    line: int = 0


@dataclass(frozen=True, slots=True)
class Route:
    method: str  # GET, POST, ... or ANY
    path: str
    handler: str | None  # qualified name or expression of the handler, when known
    line: int


@dataclass(slots=True)
class ParsedFile:
    language: str
    supported: bool = True
    has_errors: bool = False
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[Import] = field(default_factory=list)
    routes: list[Route] = field(default_factory=list)
    tags: set[str] = field(default_factory=set)

    def top_level(self) -> list[Symbol]:
        return [s for s in self.symbols if s.container is None]

    def members(self, index: int) -> list[Symbol]:
        return [s for s in self.symbols if s.container == index]


# --- language tables ---------------------------------------------------------------

@dataclass(frozen=True)
class _Spec:
    definitions: dict[str, SymbolKind]
    containers: dict[str, str]  # node type -> field holding the member list
    wrappers: dict[str, str]  # wrapper node type -> field holding the wrapped definition
    attachable: frozenset[str]  # siblings attached to the definition below them
    calls: frozenset[str]
    imports: frozenset[str]


_COMMENTS = frozenset({"comment", "line_comment", "block_comment"})

_JS_DEFINITIONS = {
    "function_declaration": SymbolKind.FUNCTION,
    "generator_function_declaration": SymbolKind.FUNCTION,
    "class_declaration": SymbolKind.CLASS,
    "method_definition": SymbolKind.METHOD,
}
_TS_DEFINITIONS = {
    **_JS_DEFINITIONS,
    "abstract_class_declaration": SymbolKind.CLASS,
    "interface_declaration": SymbolKind.INTERFACE,
    "type_alias_declaration": SymbolKind.TYPE,
    "enum_declaration": SymbolKind.ENUM,
    "internal_module": SymbolKind.MODULE,
    "function_signature": SymbolKind.FUNCTION,
}
_JS_FUNCTION_VALUES = frozenset({"arrow_function", "function_expression", "function", "generator_function"})
_JS_CLASS_VALUES = frozenset({"class", "class_expression"})
_JS_WRAPPERS = {"export_statement": "declaration"}
_TS_WRAPPERS = {"export_statement": "declaration", "ambient_declaration": ""}

_SPECS: dict[str, _Spec] = {
    "python": _Spec(
        definitions={"function_definition": SymbolKind.FUNCTION, "class_definition": SymbolKind.CLASS},
        containers={"class_definition": "body"},
        wrappers={"decorated_definition": "definition"},
        attachable=frozenset({"comment"}),
        calls=frozenset({"call"}),
        imports=frozenset({"import_statement", "import_from_statement", "future_import_statement"}),
    ),
    "javascript": _Spec(
        definitions=_JS_DEFINITIONS,
        containers={"class_declaration": "body", "class": "body"},
        wrappers=_JS_WRAPPERS,
        attachable=frozenset({"comment", "decorator"}),
        calls=frozenset({"call_expression", "new_expression"}),
        imports=frozenset({"import_statement"}),
    ),
    "typescript": _Spec(
        definitions=_TS_DEFINITIONS,
        containers={"class_declaration": "body", "abstract_class_declaration": "body", "class": "body",
                    "internal_module": "body"},
        wrappers=_TS_WRAPPERS,
        attachable=frozenset({"comment", "decorator"}),
        calls=frozenset({"call_expression", "new_expression"}),
        imports=frozenset({"import_statement"}),
    ),
    "go": _Spec(
        definitions={
            "function_declaration": SymbolKind.FUNCTION,
            "method_declaration": SymbolKind.METHOD,
            "type_declaration": SymbolKind.TYPE,  # refined per type_spec
        },
        containers={},
        wrappers={},
        attachable=frozenset({"comment"}),
        calls=frozenset({"call_expression"}),
        imports=frozenset({"import_declaration"}),
    ),
    "java": _Spec(
        definitions={
            "class_declaration": SymbolKind.CLASS,
            "record_declaration": SymbolKind.CLASS,
            "interface_declaration": SymbolKind.INTERFACE,
            "annotation_type_declaration": SymbolKind.INTERFACE,
            "enum_declaration": SymbolKind.ENUM,
            "method_declaration": SymbolKind.METHOD,
            "constructor_declaration": SymbolKind.METHOD,
            "compact_constructor_declaration": SymbolKind.METHOD,
        },
        containers={
            "class_declaration": "body", "record_declaration": "body", "interface_declaration": "body",
            "annotation_type_declaration": "body", "enum_declaration": "body",
        },
        wrappers={},
        attachable=frozenset({"line_comment", "block_comment"}),
        calls=frozenset({"method_invocation", "object_creation_expression"}),
        imports=frozenset({"import_declaration"}),
    ),
    "rust": _Spec(
        definitions={
            "function_item": SymbolKind.FUNCTION,
            "function_signature_item": SymbolKind.FUNCTION,
            "struct_item": SymbolKind.STRUCT,
            "union_item": SymbolKind.STRUCT,
            "enum_item": SymbolKind.ENUM,
            "trait_item": SymbolKind.TRAIT,
            "impl_item": SymbolKind.IMPL,
            "type_item": SymbolKind.TYPE,
            "mod_item": SymbolKind.MODULE,
            "macro_definition": SymbolKind.FUNCTION,
        },
        containers={"impl_item": "body", "trait_item": "body", "mod_item": "body"},
        wrappers={},
        attachable=frozenset({"line_comment", "block_comment", "attribute_item"}),
        calls=frozenset({"call_expression"}),
        imports=frozenset({"use_declaration"}),
    ),
}
_SPECS["tsx"] = _SPECS["typescript"]

_GRAMMARS: dict[str, Callable[[], object]] = {
    "python": tree_sitter_python.language,
    "javascript": tree_sitter_javascript.language,
    "typescript": tree_sitter_typescript.language_typescript,
    "tsx": tree_sitter_typescript.language_tsx,
    "go": tree_sitter_go.language,
    "java": tree_sitter_java.language,
    "rust": tree_sitter_rust.language,
}
SUPPORTED_LANGUAGES = frozenset(_GRAMMARS)

_languages: dict[str, Language] = {}
_languages_lock = threading.Lock()
_parsers = threading.local()  # tree-sitter parsers are not safe to share between threads

# Import prefixes that mark a file as talking to a database.
_DATABASE_MODULES = (
    "sqlalchemy", "sqlmodel", "psycopg", "psycopg2", "asyncpg", "aiosqlite", "sqlite3", "pymongo", "motor",
    "django.db", "peewee", "tortoise", "databases", "pymysql", "mysql", "prisma", "@prisma/client", "typeorm",
    "sequelize", "mongoose", "mongodb", "knex", "pg", "mysql2", "better-sqlite3", "drizzle-orm", "kysely",
    "gorm.io", "database/sql", "github.com/jmoiron/sqlx", "github.com/jackc/pgx", "go.mongodb.org",
    "java.sql", "javax.persistence", "jakarta.persistence", "org.springframework.data", "org.hibernate",
    "org.jooq", "diesel", "sqlx", "sea_orm", "rusqlite", "tokio_postgres", "postgres", "redis", "ioredis",
)

_HTTP_VERBS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})
_PY_ROUTE_ATTRS = _HTTP_VERBS | {"route", "api_route", "websocket"}
_JS_ROUTE_PROPS = _HTTP_VERBS | {"all"}
_NEST_DECORATORS = {"Get", "Post", "Put", "Patch", "Delete", "Head", "Options", "All"}
_GO_ROUTE_FIELDS = {
    "GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "Any", "Get", "Post", "Put", "Patch", "Delete",
    "Head", "Options", "Handle", "HandleFunc", "Method",
}
_SPRING_MAPPINGS = {
    "GetMapping": "GET", "PostMapping": "POST", "PutMapping": "PUT", "PatchMapping": "PATCH",
    "DeleteMapping": "DELETE", "RequestMapping": "ANY",
}
_RUST_ROUTE_ATTRS = _HTTP_VERBS | {"route"}
# FastAPI runs the function passed to Depends()/Security() for the endpoint: record it as a call.
_INJECTION_CALLS = frozenset({"Depends", "Security", "fastapi.Depends", "fastapi.Security"})

_WHITESPACE_RE = re.compile(r"\s+")
_GENERIC_ARGS_RE = re.compile(r"<.*>|\[.*\]")
_MAX_SIGNATURE = 240
_MAX_CALLS = 200


def _language(name: str) -> Language:
    with _languages_lock:
        if name not in _languages:
            _languages[name] = Language(_GRAMMARS[name]())
        return _languages[name]


def _parser(name: str) -> Parser:
    cache: dict[str, Parser] = getattr(_parsers, "cache", None) or {}
    _parsers.cache = cache
    if name not in cache:
        cache[name] = Parser(_language(name))
    return cache[name]


def parse_source(text: str, language: str) -> ParsedFile:
    """Parse ``text`` (newline-normalized) written in ``language`` (see languages.py)."""
    if language not in SUPPORTED_LANGUAGES:
        return ParsedFile(language=language, supported=False)
    source = text.encode("utf-8")
    tree = _parser(language).parse(source)
    walker = _Walker(language, source)
    walker.walk(tree.root_node)
    result = walker.result
    result.has_errors = tree.root_node.has_error
    if result.routes:
        result.tags.add("http_routes")
    if any(_is_database_module(imp.module) for imp in result.imports):
        result.tags.add("database")
    return result


def _is_database_module(module: str) -> bool:
    normalized = module.replace("::", ".").lstrip("@").lower()
    for prefix in _DATABASE_MODULES:
        p = prefix.lstrip("@").lower()
        if normalized == p or normalized.startswith((p + ".", p + "/")):
            return True
    return False


# --- node helpers --------------------------------------------------------------------

def _end_row(node: Node) -> int:
    """0-based last row holding the node's text. A node ending at column 0 ends on the row before."""
    end = node.end_point
    if end.column == 0 and end.row > node.start_point.row:
        return end.row - 1
    return end.row


def _iter_tree(node: Node) -> Iterator[Node]:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _string_value(node: Node | None, source: bytes) -> str | None:
    """The value of a string literal node, without quotes; None for anything else."""
    if node is None:
        return None
    if node.type in {"string", "string_literal", "interpreted_string_literal", "raw_string_literal",
                     "template_string"}:
        raw = source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")
        if node.type == "template_string" and "${" in raw:
            return None
        return re.sub(r"^[rbuf]*([\"'`]{1,3})|([\"'`]{1,3})$", "", raw, flags=re.IGNORECASE)
    if node.type == "concatenated_string":
        return None
    return None


class _Walker:
    def __init__(self, language: str, source: bytes) -> None:
        self.language = language
        self.spec = _SPECS[language]
        self.source = source
        self.result = ParsedFile(language=language)

    # -- text ---------------------------------------------------------------------
    def text(self, node: Node | None) -> str:
        if node is None:
            return ""
        return self.source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")

    def signature(self, node: Node, body: Node | None) -> str:
        end = body.start_byte if body is not None else node.end_byte
        header = self.source[node.start_byte:end].decode("utf-8", errors="replace")
        collapsed = _WHITESPACE_RE.sub(" ", header).strip().rstrip("{").rstrip()
        return collapsed[:_MAX_SIGNATURE]

    # -- traversal --------------------------------------------------------------------
    def walk(self, root: Node) -> None:
        self.visit_block(root, container=None, owner=None, owner_kind=None)

    def visit_block(self, block: Node, container: int | None, owner: str | None,
                    owner_kind: SymbolKind | None) -> None:
        children = list(block.named_children)
        # Java enums keep their methods in an enum_body_declarations child.
        expanded: list[Node] = []
        for child in children:
            if child.type == "enum_body_declarations":
                expanded.extend(child.named_children)
            else:
                expanded.append(child)
        for child in expanded:
            self.visit_statement(child, container, owner, owner_kind)

    def visit_statement(self, node: Node, container: int | None, owner: str | None,
                        owner_kind: SymbolKind | None) -> None:
        outer = node
        inner = node
        if node.type in self.spec.wrappers:
            field_name = self.spec.wrappers[node.type]
            wrapped = node.child_by_field_name(field_name) if field_name else None
            if wrapped is None and not field_name:
                wrapped = next((c for c in node.named_children if c.type in self.spec.definitions), None)
            value = node.child_by_field_name("value") if node.type == "export_statement" else None
            if wrapped is None and value is not None and value.type in _JS_FUNCTION_VALUES | _JS_CLASS_VALUES:
                # export default function () {}, export default () => {}, export default class {}
                kind = SymbolKind.CLASS if value.type in _JS_CLASS_VALUES else SymbolKind.FUNCTION
                self.add_definition(node, value, kind, container, owner, owner_kind, header_node=node)
                return
            if wrapped is None:
                self.visit_module_code(node, owner)
                return
            inner = wrapped
        if inner.type in self.spec.imports:
            self.collect_import(inner)
            return
        if inner.type == "expression_statement" and inner.named_child_count == 1:
            only = inner.named_children[0]
            if only.type in self.spec.definitions:  # TypeScript namespaces are wrapped this way
                inner = only

        if self.language == "go" and inner.type == "type_declaration":
            self.visit_go_types(outer, inner)
            return
        if self.language == "rust" and inner.type == "mod_item" and inner.child_by_field_name("body") is None:
            self.visit_module_code(outer, owner)
            return
        if inner.type in self.spec.definitions:
            self.add_definition(outer, inner, self.spec.definitions[inner.type], container, owner, owner_kind)
            return
        if self.language in {"javascript", "typescript", "tsx"} and inner.type in {
            "lexical_declaration", "variable_declaration"
        }:
            declarators = [c for c in inner.named_children if c.type == "variable_declarator"]
            if len(declarators) == 1:
                value = declarators[0].child_by_field_name("value")
                name_node = declarators[0].child_by_field_name("name")
                if value is not None and name_node is not None and name_node.type == "identifier":
                    if value.type in _JS_FUNCTION_VALUES:
                        self.add_definition(outer, value, SymbolKind.FUNCTION, container, owner, owner_kind,
                                            name=self.text(name_node), header_node=inner)
                        return
                    if value.type in _JS_CLASS_VALUES:
                        self.add_definition(outer, value, SymbolKind.CLASS, container, owner, owner_kind,
                                            name=self.text(name_node), header_node=inner)
                        return
        self.visit_module_code(outer, owner)

    def visit_module_code(self, node: Node, owner: str | None) -> None:
        """Statements that aren't definitions: look for imports (require) and route registrations."""
        for current in _iter_tree(node):
            if current.type in self.spec.calls:
                self.inspect_call(current, handler_owner=owner)
            elif current.type == "export_statement" and current.child_by_field_name("source") is not None:
                module = _string_value(current.child_by_field_name("source"), self.source)
                if module:
                    self.result.imports.append(Import(module=module, line=current.start_point.row + 1))

    # -- definitions ---------------------------------------------------------------------
    def leading_start_row(self, node: Node) -> int:
        start = node.start_point.row
        prev = node.prev_named_sibling
        while prev is not None and prev.type in self.spec.attachable:
            if _end_row(prev) < start - 1:
                break  # a blank line separates them
            before = prev.prev_named_sibling
            if before is not None and _end_row(before) >= prev.start_point.row:
                break  # a trailing comment on the previous statement's line
            start = prev.start_point.row
            prev = before
        return start

    def name_of(self, node: Node, kind: SymbolKind) -> str:
        if node.type == "impl_item":
            return self.base_name(self.text(node.child_by_field_name("type"))) or "impl"
        if node.type == "macro_definition":
            return f"{self.text(node.child_by_field_name('name'))}!"
        name_node = node.child_by_field_name("name")
        if name_node is not None:
            return self.text(name_node)
        if node.type in {"constructor_declaration", "compact_constructor_declaration"}:
            return "<init>"
        return "default" if kind in {SymbolKind.FUNCTION, SymbolKind.CLASS} else "<anonymous>"

    def add_definition(
        self,
        outer: Node,
        node: Node,
        kind: SymbolKind,
        container: int | None,
        owner: str | None,
        owner_kind: SymbolKind | None,
        *,
        name: str | None = None,
        header_node: Node | None = None,
        decl_node: Node | None = None,
    ) -> int:
        name = name or self.name_of(node, kind)
        if kind == SymbolKind.FUNCTION and owner_kind in _OWNER_KINDS:
            kind = SymbolKind.METHOD
        parent = owner
        if node.type == "method_declaration" and self.language == "go":
            parent = self.go_receiver(node)
            container = None
        qualified = f"{parent}.{name}" if parent else name
        body = node.child_by_field_name("body")
        signature_node = header_node or node
        signature_body = body if header_node is None else node.child_by_field_name("body")
        symbol_index = len(self.result.symbols)
        start_row = self.leading_start_row(outer)
        decl = decl_node or (header_node if header_node is not None else node)
        self.result.symbols.append(
            Symbol(
                name=name,
                qualified_name=qualified,
                kind=kind,
                start_line=start_row + 1,
                end_line=_end_row(outer) + 1,
                decl_line=decl.start_point.row + 1,
                signature=self.signature(signature_node, signature_body),
                parent=parent,
                container=container,
                bases=self.bases_of(node),
            )
        )
        self.decorator_routes(outer, node, qualified)

        if kind in _CALLABLE_KINDS:
            calls = self.collect_calls(body if body is not None else node, handler_owner=qualified)
            parameters = node.child_by_field_name("parameters") if self.language == "python" else None
            if parameters is not None:  # defaults such as session=Depends(get_session)
                calls += tuple(c for c in self.collect_calls(parameters, qualified) if c not in calls)
            self.result.symbols[symbol_index] = _with_calls(self.result.symbols[symbol_index], calls)
        elif node.type in self.spec.containers:
            members = node.child_by_field_name(self.spec.containers[node.type])
            if members is not None:
                # Functions in a namespace or Rust mod stay functions; in a class they're methods.
                self.visit_block(members, symbol_index, qualified, None if kind == SymbolKind.MODULE else kind)
        return symbol_index

    def visit_go_types(self, outer: Node, declaration: Node) -> None:
        specs = [c for c in declaration.named_children if c.type in {"type_spec", "type_alias"}]
        for spec in specs:
            type_node = spec.child_by_field_name("type")
            kind = {"struct_type": SymbolKind.STRUCT, "interface_type": SymbolKind.INTERFACE}.get(
                type_node.type if type_node is not None else "", SymbolKind.TYPE
            )
            range_node = outer if len(specs) == 1 else spec
            self.result.symbols.append(
                Symbol(
                    name=self.text(spec.child_by_field_name("name")),
                    qualified_name=self.text(spec.child_by_field_name("name")),
                    kind=kind,
                    start_line=self.leading_start_row(range_node) + 1,
                    end_line=_end_row(range_node) + 1,
                    decl_line=spec.start_point.row + 1,
                    signature=self.signature(spec, None).split("{")[0].strip()[:_MAX_SIGNATURE],
                    bases=self.go_embedded(type_node),
                )
            )

    def go_receiver(self, node: Node) -> str | None:
        receiver = node.child_by_field_name("receiver")
        if receiver is None:
            return None
        for param in receiver.named_children:
            type_node = param.child_by_field_name("type")
            if type_node is not None:
                return self.base_name(self.text(type_node).lstrip("*"))
        return None

    def go_embedded(self, type_node: Node | None) -> tuple[str, ...]:
        if type_node is None:
            return ()
        names: list[str] = []
        if type_node.type == "struct_type":
            for field_list in type_node.named_children:
                for decl in field_list.named_children:
                    if decl.type == "field_declaration" and decl.child_by_field_name("name") is None:
                        type_child = decl.child_by_field_name("type")
                        if type_child is not None:
                            names.append(self.base_name(self.text(type_child).lstrip("*")))
        elif type_node.type == "interface_type":
            for elem in type_node.named_children:
                if elem.type in {"type_elem", "constraint_elem"}:
                    names.append(self.base_name(self.text(elem)))
        return tuple(n for n in names if n)

    def base_name(self, text: str) -> str:
        return _GENERIC_ARGS_RE.sub("", _WHITESPACE_RE.sub("", text)).strip()

    def bases_of(self, node: Node) -> tuple[str, ...]:
        names: list[str] = []
        if self.language == "python" and node.type == "class_definition":
            superclasses = node.child_by_field_name("superclasses")
            if superclasses is not None:
                names = [self.text(arg) for arg in superclasses.named_children
                         if arg.type in {"identifier", "attribute"}]
        elif self.language in {"javascript", "typescript", "tsx"} and node.type in {
            "class_declaration", "abstract_class_declaration", "class", "class_expression"
        }:
            for child in node.named_children:
                if child.type != "class_heritage":
                    continue
                clauses = [c for c in child.named_children if c.type in {"extends_clause", "implements_clause"}]
                if not clauses:  # JavaScript: class_heritage holds the expression directly
                    names.extend(self.text(c) for c in child.named_children)
                for clause in clauses:
                    names.extend(self.text(c) for c in clause.named_children if c.type != "type_arguments")
        elif self.language in {"typescript", "tsx"} and node.type == "interface_declaration":
            for child in node.named_children:
                if child.type == "extends_type_clause":
                    names.extend(self.text(c) for c in child.named_children)
        elif self.language == "java":
            for field_name in ("superclass", "interfaces"):
                clause = node.child_by_field_name(field_name)
                if clause is not None:
                    names.extend(self.text(t) for t in _iter_tree(clause)
                                 if t.type in {"type_identifier", "scoped_type_identifier"}
                                 and t.parent is not None and t.parent.type != "scoped_type_identifier")
            for child in node.named_children:
                if child.type == "extends_interfaces":
                    names.extend(self.text(t) for t in _iter_tree(child) if t.type == "type_identifier")
        elif self.language == "rust":
            if node.type == "impl_item":
                trait = node.child_by_field_name("trait")
                if trait is not None:
                    names.append(self.text(trait))
            elif node.type == "trait_item":
                bounds = node.child_by_field_name("bounds")
                if bounds is not None:
                    names.extend(self.text(b) for b in bounds.named_children)
        cleaned = [self.base_name(n) for n in names]
        return tuple(dict.fromkeys(n for n in cleaned if n))

    # -- calls and routes ------------------------------------------------------------
    def collect_calls(self, node: Node, handler_owner: str | None) -> tuple[str, ...]:
        calls: dict[str, None] = {}
        for current in _iter_tree(node):
            if current.type in {"jsx_opening_element", "jsx_self_closing_element"}:
                # <UserCard /> renders a component: a reference like a call.
                component = self.text(current.child_by_field_name("name"))
                if component[:1].isupper() and len(calls) < _MAX_CALLS:
                    calls.setdefault(component, None)
                continue
            if current.type not in self.spec.calls:
                continue
            callee = self.callee(current)
            if callee and len(calls) < _MAX_CALLS:
                calls.setdefault(callee, None)
                if callee in _INJECTION_CALLS:
                    for argument in self.arguments(current):
                        dependency = self.handler_name(argument)
                        if dependency:
                            calls.setdefault(dependency, None)
            self.inspect_call(current, handler_owner=handler_owner)
        return tuple(calls)

    def callee(self, call: Node) -> str | None:
        if call.type in {"new_expression", "object_creation_expression"}:
            target = call.child_by_field_name("constructor") or call.child_by_field_name("type")
            return self.base_name(self.text(target)) or None
        if call.type == "method_invocation":
            name = self.text(call.child_by_field_name("name"))
            obj = call.child_by_field_name("object")
            return f"{self.dotted(obj)}.{name}" if obj is not None else name
        function = call.child_by_field_name("function")
        if function is None:
            return None
        if function.type == "import":  # dynamic import("module")
            return None
        return self.dotted(function) or None

    def dotted(self, node: Node | None) -> str:
        """Render a callee as a dotted path; non-name parts become '?'."""
        if node is None:
            return "?"
        kind = node.type
        if kind in {"identifier", "property_identifier", "field_identifier", "type_identifier", "this", "self",
                    "super", "private_property_identifier", "package_identifier", "crate"}:
            return self.text(node)
        if kind in {"attribute", "member_expression", "selector_expression", "field_expression"}:
            obj = (node.child_by_field_name("object") or node.child_by_field_name("operand")
                   or node.child_by_field_name("value"))
            prop = (node.child_by_field_name("attribute") or node.child_by_field_name("property")
                    or node.child_by_field_name("field"))
            return f"{self.dotted(obj)}.{self.text(prop)}"
        if kind in {"scoped_identifier", "scoped_type_identifier"}:
            return self.text(node).replace("::", ".")
        if kind == "generic_function":
            return self.dotted(node.child_by_field_name("function"))
        if kind == "parenthesized_expression" and node.named_child_count == 1:
            return self.dotted(node.named_children[0])
        return "?"

    def inspect_call(self, call: Node, handler_owner: str | None) -> None:
        """Record imports made through calls (require) and route registrations."""
        language = self.language
        if language in {"javascript", "typescript", "tsx"} and call.type == "call_expression":
            function = call.child_by_field_name("function")
            args = self.arguments(call)
            if function is not None and function.type in {"identifier", "import"} and \
                    self.text(function) in {"require", "import"} and args:
                module = _string_value(args[0], self.source)
                if module:
                    self.result.imports.append(Import(module=module, line=call.start_point.row + 1))
                return
            if function is not None and function.type == "member_expression" and len(args) >= 2:
                prop = self.text(function.child_by_field_name("property"))
                path = _string_value(args[0], self.source)
                if prop in _JS_ROUTE_PROPS and path is not None and path.startswith("/"):
                    handler = self.handler_name(args[-1]) or handler_owner
                    method = "ANY" if prop == "all" else prop.upper()
                    self.result.routes.append(Route(method, path, handler, call.start_point.row + 1))
        elif language == "go" and call.type == "call_expression":
            function = call.child_by_field_name("function")
            args = self.arguments(call)
            if function is not None and function.type == "selector_expression" and len(args) >= 2:
                field_name = self.text(function.child_by_field_name("field"))
                path = _string_value(args[0], self.source)
                if field_name in _GO_ROUTE_FIELDS and path is not None:
                    method, _, rest = path.partition(" ")
                    if rest.startswith("/") and method.isupper():  # Go 1.22 "GET /path" patterns
                        path = rest
                    else:
                        method = field_name.upper() if field_name.upper() in {
                            v.upper() for v in _HTTP_VERBS} else "ANY"
                    if path.startswith("/"):
                        handler = self.handler_name(args[-1]) or handler_owner
                        self.result.routes.append(Route(method, path, handler, call.start_point.row + 1))
        elif language == "rust" and call.type == "call_expression":
            function = call.child_by_field_name("function")
            args = self.arguments(call)
            if function is not None and function.type == "field_expression" and \
                    self.text(function.child_by_field_name("field")) == "route" and len(args) >= 2:
                path = _string_value(args[0], self.source)
                method_call = args[1]
                if path and method_call.type == "call_expression":
                    verb = self.text(method_call.child_by_field_name("function")).split("::")[-1]
                    inner_args = self.arguments(method_call)
                    handler = self.handler_name(inner_args[0]) if inner_args else None
                    method = verb.upper() if verb in _HTTP_VERBS else "ANY"
                    self.result.routes.append(Route(method, path, handler, call.start_point.row + 1))

    def arguments(self, call: Node) -> list[Node]:
        args = call.child_by_field_name("arguments")
        if args is None:
            return []
        return [a for a in args.named_children if a.type not in _COMMENTS]

    def handler_name(self, node: Node) -> str | None:
        if node.type in {"identifier", "member_expression", "selector_expression", "scoped_identifier",
                         "attribute", "field_expression"}:
            return self.dotted(node).replace("?.", "") or None
        return None

    def decorator_routes(self, outer: Node, node: Node, qualified: str) -> None:
        language = self.language
        if language == "python" and outer.type == "decorated_definition":
            for decorator in outer.named_children:
                if decorator.type != "decorator" or not decorator.named_children:
                    continue
                call = decorator.named_children[0]
                if call.type != "call":
                    continue
                function = call.child_by_field_name("function")
                if function is None or function.type != "attribute":
                    continue
                attr = self.text(function.child_by_field_name("attribute"))
                args = self.arguments(call)
                path = _string_value(args[0], self.source) if args else None
                if attr not in _PY_ROUTE_ATTRS or path is None:
                    continue
                method = attr.upper() if attr in _HTTP_VERBS else "ANY"
                if attr in {"route", "api_route"}:
                    methods = self.python_methods_kwarg(args)
                    method = ",".join(methods) if methods else ("GET" if attr == "route" else "ANY")
                elif attr == "websocket":
                    method = "WEBSOCKET"
                self.result.routes.append(Route(method, path, qualified, decorator.start_point.row + 1))
        elif language in {"typescript", "tsx", "javascript"} and node.type == "method_definition":
            for decorator in self.preceding(outer, "decorator"):
                call = decorator.named_children[0] if decorator.named_children else None
                if call is None or call.type != "call_expression":
                    continue
                name = self.text(call.child_by_field_name("function"))
                if name in _NEST_DECORATORS:
                    args = self.arguments(call)
                    path = _string_value(args[0], self.source) if args else ""
                    method = "ANY" if name == "All" else name.upper()
                    self.result.routes.append(Route(method, path or "/", qualified, decorator.start_point.row + 1))
        elif language == "java" and node.type == "method_declaration":
            for child in node.named_children:
                if child.type != "modifiers":
                    continue
                for annotation in child.named_children:
                    if annotation.type not in {"annotation", "marker_annotation"}:
                        continue
                    name = self.text(annotation.child_by_field_name("name"))
                    if name not in _SPRING_MAPPINGS:
                        continue
                    path = ""
                    arguments = annotation.child_by_field_name("arguments")
                    if arguments is not None:
                        for string_node in _iter_tree(arguments):
                            value = _string_value(string_node, self.source)
                            if value is not None:
                                path = value
                                break
                    self.result.routes.append(
                        Route(_SPRING_MAPPINGS[name], path or "/", qualified, annotation.start_point.row + 1)
                    )
        elif language == "rust" and node.type == "function_item":
            for attribute_item in self.preceding(outer, "attribute_item"):
                attribute = attribute_item.named_children[0] if attribute_item.named_children else None
                if attribute is None:
                    continue
                verb = self.text(attribute.named_children[0]) if attribute.named_children else ""
                if verb not in _RUST_ROUTE_ATTRS:
                    continue
                path = next((_string_value(n, self.source) for n in _iter_tree(attribute)
                             if n.type == "string_literal"), None)
                if path:
                    method = verb.upper() if verb in _HTTP_VERBS else "ANY"
                    self.result.routes.append(Route(method, path, qualified, attribute_item.start_point.row + 1))

    def preceding(self, node: Node, node_type: str) -> list[Node]:
        """Siblings of ``node`` of ``node_type`` directly above it (decorators, attributes)."""
        found: list[Node] = []
        prev = node.prev_named_sibling
        while prev is not None and (prev.type == node_type or prev.type in _COMMENTS):
            if prev.type == node_type:
                found.append(prev)
            prev = prev.prev_named_sibling
        # TypeScript also nests class decorators inside the declaration itself.
        found.extend(c for c in node.named_children if c.type == node_type)
        return found

    def python_methods_kwarg(self, args: list[Node]) -> list[str]:
        for arg in args:
            if arg.type == "keyword_argument" and self.text(arg.child_by_field_name("name")) == "methods":
                value = arg.child_by_field_name("value")
                if value is not None:
                    return [v.upper() for v in (_string_value(n, self.source) for n in value.named_children) if v]
        return []

    # -- imports --------------------------------------------------------------------------
    def collect_import(self, node: Node) -> None:
        line = node.start_point.row + 1
        add = self.result.imports.append
        language = self.language
        if language == "python":
            if node.type == "import_statement":
                for name in node.named_children:
                    if name.type == "aliased_import":
                        add(Import(self.text(name.child_by_field_name("name")),
                                   alias=self.text(name.child_by_field_name("alias")), line=line))
                    else:
                        add(Import(self.text(name), line=line))
            else:
                module_node = node.child_by_field_name("module_name")
                module = self.text(module_node) if module_node is not None else "__future__"
                names = []
                for child in node.children_by_field_name("name"):
                    target = child.child_by_field_name("name") if child.type == "aliased_import" else child
                    names.append(self.text(target))
                if any(c.type == "wildcard_import" for c in node.named_children):
                    names.append("*")
                add(Import(module, tuple(names), line=line))
        elif language in {"javascript", "typescript", "tsx"}:
            module = _string_value(node.child_by_field_name("source"), self.source)
            if module is None:
                return
            names: list[str] = []
            for clause in node.named_children:
                if clause.type != "import_clause":
                    continue
                for part in _iter_tree(clause):
                    if part.type == "import_specifier":
                        names.append(self.text(part.child_by_field_name("name")))
                    elif part.type == "identifier" and part.parent is not None and part.parent.type in {
                        "import_clause", "namespace_import"
                    }:
                        names.append(self.text(part))
            add(Import(module, tuple(names), line=line))
        elif language == "go":
            for spec in _iter_tree(node):
                if spec.type == "import_spec":
                    path = _string_value(spec.child_by_field_name("path"), self.source)
                    alias_node = spec.child_by_field_name("name")
                    if path:
                        add(Import(path, alias=self.text(alias_node) if alias_node is not None else None,
                                   line=spec.start_point.row + 1))
        elif language == "java":
            parts = [c for c in node.named_children if c.type in {"scoped_identifier", "identifier"}]
            if parts:
                module = self.text(parts[0])
                wildcard = any(c.type == "asterisk" for c in node.named_children)
                add(Import(module, ("*",) if wildcard else (module.rsplit(".", 1)[-1],), line=line))
        elif language == "rust":
            argument = node.child_by_field_name("argument")
            if argument is None:
                return
            if argument.type == "scoped_use_list":
                path = self.text(argument.child_by_field_name("path"))
                use_list = argument.child_by_field_name("list")
                names = [self.text(n).split("::")[-1] for n in use_list.named_children] if use_list else []
                add(Import(path, tuple(names), line=line))
            elif argument.type == "use_as_clause":
                path = self.text(argument.child_by_field_name("path"))
                add(Import(path.rsplit("::", 1)[0], (path.rsplit("::", 1)[-1],),
                           alias=self.text(argument.child_by_field_name("alias")), line=line))
            else:
                path = self.text(argument)
                head, _, last = path.rpartition("::")
                add(Import(head or path, (last,) if head else (), line=line))


def _with_calls(symbol: Symbol, calls: tuple[str, ...]) -> Symbol:
    return Symbol(
        name=symbol.name, qualified_name=symbol.qualified_name, kind=symbol.kind,
        start_line=symbol.start_line, end_line=symbol.end_line, decl_line=symbol.decl_line,
        signature=symbol.signature, parent=symbol.parent, container=symbol.container,
        bases=symbol.bases, calls=calls,
    )
