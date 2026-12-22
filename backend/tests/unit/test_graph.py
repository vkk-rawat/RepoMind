"""Code graph: module resolution and name resolution per language, and what stays unresolved."""

from __future__ import annotations

from textwrap import dedent

from app.ingestion.graph import Edge, EdgeKind, Resolution, build_graph, go_module_paths, graph_stats
from app.ingestion.languages import detect_language
from app.ingestion.parser import parse_source


def graph(files: dict[str, str], go_modules: dict[str, str] | None = None) -> list[Edge]:
    parsed = {path: parse_source(dedent(text), detect_language(path)) for path, text in files.items()}
    return build_graph(parsed, go_modules)


def call(edges: list[Edge], source: str, target: str) -> Edge:
    matches = [e for e in edges if e.kind == EdgeKind.CALL and e.source_symbol == source and e.target == target]
    assert len(matches) == 1, [(e.source_symbol, e.target) for e in edges if e.kind == EdgeKind.CALL]
    return matches[0]


def resolved(edge: Edge) -> tuple[str | None, str | None, Resolution | None]:
    return edge.target_path, edge.target_symbol, edge.resolution


def imports_of(edges: list[Edge], path: str) -> dict[str, str | None]:
    return {e.target: e.target_path for e in edges if e.kind == EdgeKind.IMPORT and e.source_path == path}


# --- Python ------------------------------------------------------------------------------

PYTHON_REPO = {
    "backend/app/__init__.py": "",
    "backend/app/crud.py": """
        from app.models import User

        def get_user(session, user_id):
            return session.get(User, user_id)

        def create_user(session, data):
            user = User(**data)
            session.add(user)
            return user
    """,
    "backend/app/models/__init__.py": "from .user import User\n",
    "backend/app/models/user.py": """
        from sqlmodel import SQLModel

        class UserBase(SQLModel):
            email: str

        class User(UserBase):
            id: int
    """,
    "backend/app/core/__init__.py": "",
    "backend/app/core/security.py": """
        import jwt

        class TokenService:
            def issue(self, subject):
                return self.sign(subject)

            def sign(self, subject):
                return jwt.encode({"sub": subject}, "k")

        def verify(token):
            return decode_claims(token)

        def decode_claims(token):
            return jwt.decode(token, "k")
    """,
    "backend/app/api/__init__.py": "",
    "backend/app/api/routes.py": """
        import json
        from fastapi import APIRouter, Depends
        from app import crud
        from app.core import security
        from app.core.security import TokenService
        from ..models import User

        router = APIRouter()

        @router.get("/users/{user_id}")
        def read_user(user_id: int, session=Depends(get_session)):
            security.verify("token")
            TokenService.issue(None, "sub")
            user = crud.get_user(session, user_id)
            payload = json.dumps(user)
            return User(**payload)

        def get_session():
            return None
    """,
    "backend/app/utils/__init__.py": "",
    "backend/app/utils/json.py": "def dumps(value):\n    return str(value)\n",
}


def test_python_imports_resolve_across_a_source_root() -> None:
    edges = graph(PYTHON_REPO)
    assert imports_of(edges, "backend/app/api/routes.py") == {
        "json": None,  # the standard library, not backend/app/utils/json.py
        "fastapi": None,
        "app": "backend/app/crud.py",  # from app import crud: a submodule
        "app.core": "backend/app/core/security.py",
        "app.core.security": "backend/app/core/security.py",
        "..models": "backend/app/models/__init__.py",
    }


def test_python_calls_resolve_through_imports_and_locally() -> None:
    edges = graph(PYTHON_REPO)
    source = "read_user"
    assert resolved(call(edges, source, "crud.get_user")) == (
        "backend/app/crud.py", "get_user", Resolution.IMPORT)
    assert resolved(call(edges, source, "security.verify")) == (
        "backend/app/core/security.py", "verify", Resolution.IMPORT)
    assert resolved(call(edges, source, "TokenService.issue")) == (
        "backend/app/core/security.py", "TokenService.issue", Resolution.IMPORT)
    # User is re-exported by models/__init__.py: the edge points at the definition.
    assert resolved(call(edges, source, "User")) == ("backend/app/models/user.py", "User", Resolution.IMPORT)
    assert resolved(call(edges, source, "Depends")) == (None, None, None)  # a library
    assert resolved(call(edges, source, "get_session")) == (
        "backend/app/api/routes.py", "get_session", Resolution.LOCAL)  # run by Depends() for the endpoint
    assert resolved(call(edges, source, "json.dumps")) == (None, None, None)
    assert resolved(call(edges, "verify", "decode_claims")) == (
        "backend/app/core/security.py", "decode_claims", Resolution.LOCAL)
    assert resolved(call(edges, "TokenService.issue", "self.sign")) == (
        "backend/app/core/security.py", "TokenService.sign", Resolution.SELF)


def test_python_inheritance_and_routes() -> None:
    edges = graph(PYTHON_REPO)
    bases = {(e.source_symbol, e.target): resolved(e) for e in edges if e.kind == EdgeKind.INHERIT}
    assert bases == {
        ("UserBase", "SQLModel"): (None, None, None),
        ("User", "UserBase"): ("backend/app/models/user.py", "UserBase", Resolution.LOCAL),
    }
    [route] = [e for e in edges if e.kind == EdgeKind.ROUTE]
    assert route.detail == "GET /users/{user_id}"
    assert resolved(route) == ("backend/app/api/routes.py", "read_user", Resolution.LOCAL)


def test_unique_name_fallback_and_its_limits() -> None:
    edges = graph({
        "svc/a.py": """
            def handle(repo, client):
                repo.persist_order()
                client.post()
                repo.handle()

            def persist_order():
                pass
        """,
        "svc/b.py": "def post():\n    pass\n",
        "svc/c.py": "def post():\n    pass\n",
    })
    # One definition in the repository: resolved, and marked as a guess.
    assert resolved(call(edges, "handle", "repo.persist_order")) == (
        "svc/a.py", "persist_order", Resolution.UNIQUE_NAME)
    assert resolved(call(edges, "handle", "client.post")) == (None, None, None)  # two candidates
    assert resolved(call(edges, "handle", "repo.handle")) == (None, None, None)  # only itself


# --- JavaScript / TypeScript -----------------------------------------------------------------

JS_REPO = {
    "frontend/src/client/index.ts": 'export * from "./sdk.gen";\nexport type { Options } from "./types";\n',
    "frontend/src/client/sdk.gen.ts": """
        export class UsersService {
          public static readUsers(options) {
            return request(options);
          }
        }
    """,
    "frontend/src/utils.ts": """
        export const handleError = function (err) {
          console.error(err);
        };
        export default function formatDate(value) {
          return value.toString();
        }
    """,
    "frontend/src/components/UserList.tsx": """
        import { useQuery } from "@tanstack/react-query";
        import { UsersService } from "@/client";
        import formatDate, { handleError } from "../utils";
        import { Avatar } from "./Avatar";

        export function UserList() {
          const query = useQuery({ queryFn: () => UsersService.readUsers({}) });
          handleError.call(null, query.error);
          return <Avatar label={formatDate(query.data)} />;
        }
    """,
    "frontend/src/components/Avatar/index.tsx": "export function Avatar({ label }) {\n  return label;\n}\n",
}


def test_js_module_resolution() -> None:
    edges = graph(JS_REPO)
    assert imports_of(edges, "frontend/src/components/UserList.tsx") == {
        "@tanstack/react-query": None,
        "@/client": "frontend/src/client/index.ts",
        "../utils": "frontend/src/utils.ts",
        "./Avatar": "frontend/src/components/Avatar/index.tsx",
    }


def test_js_calls_follow_barrels_defaults_and_jsx() -> None:
    edges = graph(JS_REPO)
    source = "UserList"
    assert resolved(call(edges, source, "UsersService.readUsers")) == (
        "frontend/src/client/sdk.gen.ts", "UsersService.readUsers", Resolution.IMPORT)
    assert resolved(call(edges, source, "handleError.call")) == (
        "frontend/src/utils.ts", "handleError", Resolution.IMPORT)
    assert resolved(call(edges, source, "formatDate")) == (
        "frontend/src/utils.ts", "formatDate", Resolution.IMPORT)
    assert resolved(call(edges, source, "Avatar")) == (
        "frontend/src/components/Avatar/index.tsx", "Avatar", Resolution.IMPORT)
    assert resolved(call(edges, source, "useQuery")) == (None, None, None)


def test_js_barrels_with_many_re_exports_and_nested_barrels() -> None:
    files = {f"src/ui/part{i}.ts": f"export function part{i}() {{}}\n" for i in range(8)}
    files["src/ui/index.ts"] = "".join(f'export * from "./part{i}";\n' for i in range(8))
    files["src/index.ts"] = 'export * from "./ui";\n'
    files["src/app.ts"] = 'import { part7 } from "./index";\n\nexport function main() {\n  part7();\n}\n'
    files["src/loop/a.ts"] = 'export * from "./b";\n'
    files["src/loop/b.ts"] = 'export * from "./a";\n'
    files["src/uses_loop.ts"] = 'import { missing } from "./loop/a";\n\nexport function f() {\n  missing();\n}\n'
    edges = graph(files)
    assert resolved(call(edges, "main", "part7")) == ("src/ui/part7.ts", "part7", Resolution.IMPORT)
    # A re-export cycle ends; the name falls back to the file it was imported from.
    assert resolved(call(edges, "f", "missing")) == ("src/loop/a.ts", None, Resolution.IMPORT)


# --- Go ----------------------------------------------------------------------------------------

GO_REPO = {
    "go.mod": "module github.com/acme/shop\n\ngo 1.22\n",
    "internal/db/users.go": """
        package db

        func GetUser(id string) string {
        \treturn lookup(id)
        }
    """,
    "internal/db/lookup.go": "package db\n\nfunc lookup(id string) string {\n\treturn id\n}\n",
    "cmd/server/main.go": """
        package main

        import (
        \t"fmt"
        \tchi "github.com/go-chi/chi/v5"
        \t"github.com/acme/shop/internal/db"
        )

        func main() {
        \tr := chi.NewRouter()
        \tfmt.Println(db.GetUser("1"))
        \tr.Get("/health", health)
        }

        func health() {}
    """,
}


def test_go_packages_and_calls() -> None:
    modules = go_module_paths([(path, text) for path, text in GO_REPO.items()])
    assert modules == {"": "github.com/acme/shop"}
    edges = graph(GO_REPO, modules)
    assert imports_of(edges, "cmd/server/main.go") == {
        "fmt": None, "github.com/go-chi/chi/v5": None, "github.com/acme/shop/internal/db": "internal/db",
    }
    assert resolved(call(edges, "main", "db.GetUser")) == ("internal/db/users.go", "GetUser", Resolution.IMPORT)
    assert resolved(call(edges, "main", "chi.NewRouter")) == (None, None, None)
    # Go functions in the same package directory are visible without an import.
    assert resolved(call(edges, "GetUser", "lookup")) == ("internal/db/lookup.go", "lookup", Resolution.LOCAL)
    [route] = [e for e in edges if e.kind == EdgeKind.ROUTE]
    assert (route.detail, resolved(route)) == ("GET /health", ("cmd/server/main.go", "health", Resolution.LOCAL))


def test_go_without_go_mod_needs_two_matching_segments() -> None:
    files = {"internal/db/db.go": "package db\n\nfunc Open() {}\n",
             "db/db.go": "package db\n\nfunc Open() {}\n",
             "main.go": 'package main\n\nimport (\n\t"example.com/x/internal/db"\n\t"other.org/db"\n)\n'}
    assert imports_of(graph(files), "main.go") == {"example.com/x/internal/db": "internal/db", "other.org/db": None}


# --- Java ------------------------------------------------------------------------------------------

def test_java_imports_and_same_package_classes() -> None:
    edges = graph({
        "src/main/java/com/acme/users/UserService.java": """
            package com.acme.users;

            public class UserService {
                public static User find(long id) { return Repository.load(id); }
            }
        """,
        "src/main/java/com/acme/users/Repository.java": """
            package com.acme.users;

            class Repository {
                static User load(long id) { return null; }
            }
        """,
        "src/main/java/com/acme/web/UserController.java": """
            package com.acme.web;

            import com.acme.users.UserService;
            import java.util.List;

            public class UserController extends BaseController {
                public User get(long id) { return UserService.find(id); }
            }
        """,
    })
    assert imports_of(edges, "src/main/java/com/acme/web/UserController.java") == {
        "com.acme.users.UserService": "src/main/java/com/acme/users/UserService.java", "java.util.List": None,
    }
    assert resolved(call(edges, "UserController.get", "UserService.find")) == (
        "src/main/java/com/acme/users/UserService.java", "UserService.find", Resolution.IMPORT)
    assert resolved(call(edges, "UserService.find", "Repository.load")) == (
        "src/main/java/com/acme/users/Repository.java", "Repository.load", Resolution.LOCAL)


# --- Rust ------------------------------------------------------------------------------------------

def test_rust_crate_paths_and_self() -> None:
    edges = graph({
        "src/lib.rs": "pub mod db;\npub mod api;\n",
        "src/db.rs": """
            pub struct Pool;

            impl Pool {
                pub fn new() -> Self { Self::connect() }
                fn connect() -> Self { Pool }
            }

            pub fn find(id: i64) -> i64 { id }
        """,
        "src/api/mod.rs": """
            use crate::db::{self, Pool};
            use serde::Serialize;

            pub fn handler() -> i64 {
                let _pool = Pool::new();
                db::find(1)
            }
        """,
    })
    assert imports_of(edges, "src/api/mod.rs") == {"crate::db": "src/db.rs", "serde": None}
    assert resolved(call(edges, "handler", "db.find")) == ("src/db.rs", "find", Resolution.IMPORT)
    assert resolved(call(edges, "handler", "Pool.new")) == ("src/db.rs", "Pool.new", Resolution.IMPORT)
    assert resolved(call(edges, "Pool.new", "Self.connect")) == ("src/db.rs", "Pool.connect", Resolution.SELF)


# --- general ------------------------------------------------------------------------------------------

def test_unsupported_files_are_ignored_and_stats_count_by_resolution() -> None:
    edges = graph({"notes.md": "# Notes\n", "a.py": "import os\n\ndef f():\n    g()\n\ndef g():\n    pass\n"})
    stats = graph_stats(edges)
    assert stats == {"call": {"local": 1}, "import": {"unresolved": 1}}
    assert all(type(key) is str for key in [*stats, *stats["call"]])  # printable and JSON-safe


def test_unresolved_calls_on_expressions_are_dropped() -> None:
    edges = graph({"a.js": "export function f() {\n  return fetch(url).then(parse).json();\n}\n"})
    assert sorted(e.target for e in edges if e.kind == EdgeKind.CALL) == ["fetch"]
