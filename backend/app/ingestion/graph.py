"""A lightweight repository code graph: imports, calls, inheritance and HTTP routes.

Built after each indexing run from the parse results of every file. Name resolution is
best-effort, and every edge records how it was resolved:

- ``local``: defined in the same file, or for Go and Java in the same package directory;
- ``import``: reached through one of the file's imports;
- ``self``: a method of the enclosing class or type (``self.save()``, ``this.save()``);
- ``unique_name``: no import explains it, but the repository defines exactly one function
  or class with that name in the same language family;
- unresolved (no resolution): external libraries, dynamic dispatch, names it can't place.

There's no type inference, so a call on a variable (``user.save()``) resolves only by
``unique_name``. The graph enriches retrieval for flow and dependency questions; it is
not static analysis and the API presents it that way.
"""

from __future__ import annotations

import posixpath
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum

from app.ingestion.parser import ParsedFile, Symbol, SymbolKind


class EdgeKind(StrEnum):
    IMPORT = "import"
    CALL = "call"
    INHERIT = "inherit"
    ROUTE = "route"


class Resolution(StrEnum):
    LOCAL = "local"
    IMPORT = "import"
    SELF = "self"
    UNIQUE_NAME = "unique_name"


@dataclass(frozen=True, slots=True)
class Edge:
    kind: EdgeKind
    source_path: str
    source_symbol: str | None  # the calling or inheriting definition; None for imports and routes
    line: int  # the import or route line, or where the calling or inheriting definition starts
    target: str  # as written: module, callee expression, base type or route handler
    target_path: str | None = None  # a file, or a package directory for Go imports
    target_symbol: str | None = None  # qualified name
    resolution: Resolution | None = None
    detail: str | None = None  # "GET /users/{id}" for routes, the imported names for imports


_FAMILIES = {
    "python": "python", "javascript": "js", "typescript": "js", "tsx": "js",
    "go": "go", "java": "java", "rust": "rust",
}
_CALL_TARGETS = frozenset({SymbolKind.FUNCTION, SymbolKind.METHOD, SymbolKind.CLASS, SymbolKind.STRUCT})
_BASE_TARGETS = frozenset({
    SymbolKind.CLASS, SymbolKind.INTERFACE, SymbolKind.TRAIT, SymbolKind.STRUCT, SymbolKind.TYPE,
})
_RECEIVERS = frozenset({"self", "this", "cls", "super", "Self"})
_JS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts", ".d.ts")
_JS_ALIAS_PREFIXES = ("@/", "~/", "#/", "$lib/")  # path aliases set in tsconfig, Vite or SvelteKit
_GO_MODULE_RE = re.compile(r"^\s*module\s+(\S+)", re.MULTILINE)
_GO_VERSION_RE = re.compile(r"v\d+")
_MAX_DETAIL = 300
_MAX_REEXPORT_DEPTH = 5
_JS_FUNCTION_METHODS = frozenset({"call", "apply", "bind"})  # handleError.call(this, err) calls handleError

# (file or package directory, qualified name or None, how)
_Resolved = tuple[str | None, str | None, Resolution | None]
_UNRESOLVED: _Resolved = (None, None, None)


@dataclass(frozen=True, slots=True)
class _Binding:
    """What a name brought in by an import refers to."""

    path: str | None  # None: something outside the repository
    symbol: str | None = None  # qualified name in ``path``, when the import names a definition
    module: bool = False  # the name is the module or package itself


def go_module_paths(files: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Module path declared by each go.mod, keyed by its directory ("" for the root)."""
    modules: dict[str, str] = {}
    for path, text in files:
        if posixpath.basename(path) == "go.mod":
            match = _GO_MODULE_RE.search(text)
            if match:
                modules[posixpath.dirname(path)] = match.group(1).strip('"')
    return modules


def build_graph(files: dict[str, ParsedFile], go_modules: dict[str, str] | None = None) -> list[Edge]:
    """Edges for every supported file in ``files`` (repository path -> parse result)."""
    supported = {path: parsed for path, parsed in files.items() if parsed.supported and parsed.language in _FAMILIES}
    return _Graph(supported, go_modules or {}).edges()


def graph_stats(edges: Iterable[Edge]) -> dict[str, dict[str, int]]:
    """Edge counts by kind and resolution, for job statistics."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for edge in edges:
        counts[str(edge.kind)][str(edge.resolution or "unresolved")] += 1
    return {kind: dict(sorted(counter.items())) for kind, counter in sorted(counts.items())}


class _Graph:
    def __init__(self, files: dict[str, ParsedFile], go_modules: dict[str, str]) -> None:
        self.files = files
        self.go_modules = go_modules
        self.family = {path: _FAMILIES[parsed.language] for path, parsed in files.items()}
        self.qualified: dict[str, dict[str, Symbol]] = {}
        self.top: dict[str, dict[str, Symbol]] = {}
        self.by_name: dict[tuple[str, str], list[tuple[str, Symbol]]] = defaultdict(list)
        self.packages: dict[tuple[str, str], list[str]] = defaultdict(list)  # (family, directory) -> files
        self.suffixes: dict[tuple[str, str], list[str]] = defaultdict(list)  # (family, module suffix) -> files
        for path, parsed in sorted(files.items()):
            family = self.family[path]
            qualified: dict[str, Symbol] = {}
            top: dict[str, Symbol] = {}
            for symbol in parsed.symbols:
                qualified.setdefault(symbol.qualified_name, symbol)
                if symbol.container is None and symbol.parent is None:
                    top.setdefault(symbol.name, symbol)
                self.by_name[family, symbol.name].append((path, symbol))
            self.qualified[path], self.top[path] = qualified, top
            self.packages[family, posixpath.dirname(path)].append(path)
            for suffix in _module_suffixes(path, family):
                self.suffixes[family, suffix].append(path)

    # --- edges -----------------------------------------------------------------------
    def edges(self) -> list[Edge]:
        edges: list[Edge] = []
        for path, parsed in sorted(self.files.items()):
            bindings, import_edges = self.imports(path, parsed)
            edges.extend(import_edges)
            for symbol in parsed.symbols:
                seen: set[str] = set()
                for callee in symbol.calls:
                    target = self.resolve(path, bindings, symbol, callee, _CALL_TARGETS)
                    if target[2] is None and "?" in callee:
                        continue  # "?.json": an unresolved call on an expression says nothing useful
                    if callee not in seen:
                        seen.add(callee)
                        edges.append(_edge(EdgeKind.CALL, path, symbol.qualified_name, symbol.start_line, callee,
                                           target))
                for base in symbol.bases:
                    target = self.resolve(path, bindings, symbol, base, _BASE_TARGETS)
                    edges.append(_edge(EdgeKind.INHERIT, path, symbol.qualified_name, symbol.decl_line, base,
                                       target))
            for route in parsed.routes:
                handler = route.handler or ""
                target = self.resolve(path, bindings, None, handler, _CALL_TARGETS) if handler else _UNRESOLVED
                edges.append(_edge(EdgeKind.ROUTE, path, None, route.line, handler, target,
                                   detail=f"{route.method} {route.path}"))
        return edges

    def imports(self, path: str, parsed: ParsedFile) -> tuple[dict[str, _Binding], list[Edge]]:
        """Names the file's imports bring into scope, and one edge per imported module."""
        bindings: dict[str, _Binding] = {}
        edges: list[Edge] = []
        family = self.family[path]
        for item in parsed.imports:
            module_path = self.resolve_module(item.module, path)
            targets: list[str | None] = []
            names = [n for n in item.names if n != "*"]
            if family == "python" and names:
                for name in names:
                    submodule = item.module + name if item.module.endswith(".") else f"{item.module}.{name}"
                    sub_path = self.resolve_module(submodule, path)
                    if sub_path is not None:
                        bindings[name] = _Binding(sub_path, module=True)
                        targets.append(sub_path)
                    else:
                        bindings[name] = self.name_binding(module_path, name)
                        targets.append(module_path)
            elif family == "python":
                bindings[item.alias or item.module] = _Binding(module_path, module=True)
            elif family == "go":
                segments = item.module.split("/")
                last = segments[-2] if len(segments) > 1 and _GO_VERSION_RE.fullmatch(segments[-1]) else segments[-1]
                name = item.alias or last
                if name not in {"_", "."}:
                    bindings[name] = _Binding(module_path, module=True)
            elif family == "rust":
                for name in names or [item.module.split("::")[-1]]:
                    if name == "self":
                        bindings[item.alias or item.module.split("::")[-1]] = _Binding(module_path, module=True)
                    else:
                        key = item.alias if item.alias and len(names) <= 1 else name
                        bindings[key] = self.name_binding(module_path, name)
            else:  # js, java
                for name in names:
                    binding = self.name_binding(module_path, name)
                    # A JS name with no matching definition is a default or namespace import.
                    module = family == "js" and binding.symbol is None
                    bindings[name] = _Binding(binding.path, binding.symbol, module=module)
            for target_path in dict.fromkeys(targets) or [module_path]:
                edges.append(Edge(
                    EdgeKind.IMPORT, path, None, item.line, item.module, target_path, None,
                    Resolution.IMPORT if target_path is not None else None,
                    ", ".join(item.names)[:_MAX_DETAIL] or None,
                ))
        return bindings, edges

    def name_binding(self, module_path: str | None, name: str) -> _Binding:
        if module_path is None:
            return _Binding(None)
        found = self.exported(module_path, name, set(), 0)
        if found is not None:
            return _Binding(found[0], found[1].qualified_name)
        return _Binding(module_path)

    def exported(self, path: str, name: str, seen: set[str], depth: int) -> tuple[str, Symbol] | None:
        """Where a name imported from ``path`` is defined: in it, or in a module it re-exports
        (JS barrels such as ``export * from "./sdk"``, Python ``__init__`` imports, Rust ``pub use``)."""
        symbol = self.top.get(path, {}).get(name)
        if symbol is not None:
            return path, symbol
        seen.add(path)
        if depth >= _MAX_REEXPORT_DEPTH:
            return None
        follow_unnamed = self.family[path] == "js"  # export * from, export { X } from
        for item in self.files[path].imports:
            if not (name in item.names or "*" in item.names or (follow_unnamed and not item.names)):
                continue
            target = self.resolve_module(item.module, path)
            if target is not None and target not in seen and target in self.files:
                found = self.exported(target, name, seen, depth + 1)
                if found is not None:
                    return found
        return None

    # --- names -------------------------------------------------------------------------
    def resolve(self, path: str, bindings: dict[str, _Binding], source: Symbol | None, reference: str,
                kinds: frozenset[SymbolKind]) -> _Resolved:
        parts = reference.split(".")
        if len(parts) > 1 and parts[-1] in _JS_FUNCTION_METHODS and self.family[path] == "js":
            parts = parts[:-1]
        name = parts[-1]
        if not name or name == "?":
            return _UNRESOLVED
        if "?" in parts[:-1]:
            return self.unique(path, source, name, kinds)
        local = self.top[path]
        if len(parts) == 1:
            symbol = local.get(name)
            if symbol is not None and symbol.kind in kinds:
                return path, symbol.qualified_name, Resolution.LOCAL
            if name in bindings:
                return self.through(bindings[name], [], name, kinds) or self.unique(path, source, name, kinds)
            found = self.same_package(path, name, kinds)
            if found is not None:
                return found[0], found[1].qualified_name, Resolution.LOCAL
            return self.unique(path, source, name, kinds)

        head = parts[0]
        if head in _RECEIVERS:
            if len(parts) == 2 and source is not None and source.parent:
                symbol = self.qualified[path].get(f"{source.parent}.{name}")
                if symbol is not None and symbol.kind in kinds:
                    return path, symbol.qualified_name, Resolution.SELF
            return self.unique(path, source, name, kinds)
        for size in range(len(parts) - 1, 0, -1):
            key = ".".join(parts[:size])
            if key in bindings:
                return self.through(bindings[key], parts[size:], name, kinds) or self.unique(path, source, name, kinds)
        if len(parts) == 2:
            owner = local.get(head)
            owner_path = path
            if owner is None:
                found = self.same_package(path, head, _BASE_TARGETS)
                owner_path, owner = found if found is not None else (path, None)
            if owner is not None:
                symbol = self.qualified[owner_path].get(f"{owner.qualified_name}.{name}")
                if symbol is not None and symbol.kind in kinds:
                    return owner_path, symbol.qualified_name, Resolution.LOCAL
        return self.unique(path, source, name, kinds)

    def through(self, binding: _Binding, rest: list[str], name: str,
                kinds: frozenset[SymbolKind]) -> _Resolved | None:
        """Follow a name bound by an import: ``crud.get_user``, ``UserService.create``, ``getUser``.

        None means the import is internal but doesn't explain the name (a re-export, an
        imported variable), so the caller may fall back to a unique-name match.
        """
        if binding.path is None:
            return _UNRESOLVED  # a library: the call is real, its target isn't in the repository
        if binding.symbol is not None:
            found = self.find(binding.path, ".".join([binding.symbol, *rest]), kinds)
            if found is not None:
                return found[0], found[1].qualified_name, Resolution.IMPORT
            return (binding.path, binding.symbol, Resolution.IMPORT) if not rest else None
        if not binding.module:
            return None
        candidates = [".".join(rest)] if rest else [name, "default"]
        for qualified in candidates:
            found = self.find(binding.path, qualified, kinds)
            if found is not None:
                return found[0], found[1].qualified_name, Resolution.IMPORT
        return (binding.path, None, Resolution.IMPORT) if len(rest) <= 1 else None

    def find(self, target: str, qualified: str, kinds: frozenset[SymbolKind]) -> tuple[str, Symbol] | None:
        """A definition in a file, or in any file of a Go package directory."""
        paths = [target] if target in self.qualified else self.packages.get(("go", target), [])
        for path in paths:
            symbol = self.qualified[path].get(qualified)
            if symbol is not None and symbol.kind in kinds:
                return path, symbol
        return None

    def same_package(self, path: str, name: str, kinds: frozenset[SymbolKind]) -> tuple[str, Symbol] | None:
        family = self.family[path]
        if family not in {"go", "java"}:
            return None
        for other in self.packages.get((family, posixpath.dirname(path)), []):
            symbol = self.top[other].get(name)
            if other != path and symbol is not None and symbol.kind in kinds:
                return other, symbol
        return None

    def unique(self, path: str, source: Symbol | None, name: str, kinds: frozenset[SymbolKind]) -> _Resolved:
        matches = [
            (other, symbol) for other, symbol in self.by_name.get((self.family[path], name), [])
            if symbol.kind in kinds and not (other == path and source is not None and symbol == source)
        ]
        if len(matches) == 1:
            return matches[0][0], matches[0][1].qualified_name, Resolution.UNIQUE_NAME
        return _UNRESOLVED

    # --- modules -------------------------------------------------------------------------
    def resolve_module(self, module: str, importer: str) -> str | None:
        family = self.family[importer]
        if family == "python":
            return self.python_module(module, importer)
        if family == "js":
            return self.js_module(module, importer)
        if family == "go":
            return self.go_package(module)
        if family == "java":
            return _closest(self.suffixes.get(("java", module), []), importer)
        return self.rust_module(module, importer)

    def python_module(self, module: str, importer: str) -> str | None:
        if module.startswith("."):
            dots = len(module) - len(module.lstrip("."))
            base = posixpath.dirname(importer)
            for _ in range(dots - 1):
                base = posixpath.dirname(base)
            rest = module[dots:]
            stem = posixpath.join(base, *rest.split(".")) if rest else base
            candidates = [f"{stem}.py", f"{stem}.pyi", posixpath.join(stem, "__init__.py")]
            return next((c for c in candidates if c in self.files), None)
        matches = []
        for path in self.suffixes.get(("python", module), []):
            # The module's first segment must be importable from its root: a match whose root is
            # itself a package (utils/json.py for "import json") is a different module.
            depth = len(module.split(".")) + (1 if path.endswith("__init__.py") else 0)
            root = "/".join(path.split("/")[:-depth])
            if posixpath.join(root, "__init__.py") not in self.files:
                matches.append(path)
        return _closest(matches, importer)

    def js_module(self, specifier: str, importer: str) -> str | None:
        if specifier.startswith("."):
            base = posixpath.normpath(posixpath.join(posixpath.dirname(importer), specifier))
            candidates = [base, *(base + ext for ext in _JS_EXTENSIONS),
                          *(f"{base}/index{ext}" for ext in _JS_EXTENSIONS)]
            return next((c for c in candidates if c in self.files), None)
        for prefix in _JS_ALIAS_PREFIXES:
            if specifier.startswith(prefix):
                return _closest(self.suffixes.get(("js", specifier[len(prefix):]), []), importer)
        return None  # a package

    def go_package(self, import_path: str) -> str | None:
        directories = {d for (family, d) in self.packages if family == "go"}
        for module_dir, module in self.go_modules.items():
            if import_path == module or import_path.startswith(module + "/"):
                directory = "/".join(p for p in (module_dir, import_path[len(module):].strip("/")) if p)
                return directory if directory in directories else None
        # No go.mod covers it: the longest directory (two segments at least) the path ends with.
        matches = [d for d in directories if "/" in d and (import_path == d or import_path.endswith("/" + d))]
        return max(matches, key=len, default=None)

    def rust_module(self, module: str, importer: str) -> str | None:
        parts = module.split("::")
        if parts[0] == "crate":
            base, parts = _rust_crate_root(importer), parts[1:]
        elif parts[0] in {"self", "super"}:
            base = _rust_module_dir(importer)
            while parts and parts[0] == "super":
                base, parts = posixpath.dirname(base), parts[1:]
            if parts and parts[0] == "self":
                parts = parts[1:]
        else:
            return None  # another crate
        for size in range(len(parts), 0, -1):
            stem = posixpath.join(base, *parts[:size])
            for candidate in (f"{stem}.rs", f"{stem}/mod.rs"):
                if candidate in self.files:
                    return candidate
        for name in ("lib.rs", "main.rs", "mod.rs"):
            candidate = posixpath.join(base, name)
            if candidate in self.files:
                return candidate
        return None


def _edge(kind: EdgeKind, path: str, source: str | None, line: int, target: str, resolved: _Resolved,
          detail: str | None = None) -> Edge:
    target_path, target_symbol, resolution = resolved
    return Edge(kind, path, source, line, target, target_path, target_symbol, resolution, detail)


def _module_suffixes(path: str, family: str) -> Iterator[str]:
    """The module names a file can be imported by, from most to least qualified."""
    if family == "python":
        stem = re.sub(r"\.pyi?$", "", path)
        parts = stem.split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        separator = "."
    elif family == "js":
        stem = next((path[: -len(ext)] for ext in sorted(_JS_EXTENSIONS, key=len, reverse=True)
                     if path.endswith(ext)), path)
        parts = stem.split("/")
        if parts[-1] == "index" and len(parts) > 1:
            yield from _suffixes(parts[:-1], "/")
        separator = "/"
    elif family == "java":
        parts = path.removesuffix(".java").split("/")
        separator = "."
    else:
        return
    yield from _suffixes(parts, separator)


def _suffixes(parts: list[str], separator: str) -> Iterator[str]:
    for i in range(len(parts)):
        if parts[i]:
            yield separator.join(parts[i:])


def _closest(candidates: list[str], importer: str) -> str | None:
    """The candidate sharing the most leading directories with the importer, then the shortest."""
    if not candidates:
        return None
    importer_parts = importer.split("/")

    def rank(path: str) -> tuple[int, int, str]:
        shared = 0
        for mine, theirs in zip(importer_parts, path.split("/"), strict=False):
            if mine != theirs:
                break
            shared += 1
        return -shared, len(path), path

    return min(candidates, key=rank)


def _rust_crate_root(importer: str) -> str:
    parts = importer.split("/")
    if "src" in parts[:-1]:
        index = len(parts) - 2 - parts[-2::-1].index("src")
        return "/".join(parts[: index + 1])
    return posixpath.dirname(importer)


def _rust_module_dir(importer: str) -> str:
    """Directory holding the submodules of the importer's module."""
    directory, name = posixpath.split(importer)
    if name in {"mod.rs", "lib.rs", "main.rs"}:
        return directory
    return posixpath.join(directory, name.removesuffix(".rs"))
