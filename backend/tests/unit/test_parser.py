"""Tree-sitter extraction: definitions with exact ranges, imports, calls, bases, routes, tags."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from app.ingestion.parser import SUPPORTED_LANGUAGES, Import, ParsedFile, Route, Symbol, SymbolKind, parse_source


def line_of(source: str, needle: str) -> int:
    """1-based number of the first line containing ``needle``."""
    for number, line in enumerate(source.split("\n"), start=1):
        if needle in line:
            return number
    raise AssertionError(f"{needle!r} not in source")


def symbol(parsed: ParsedFile, qualified_name: str) -> Symbol:
    matches = [s for s in parsed.symbols if s.qualified_name == qualified_name]
    assert len(matches) == 1, f"{qualified_name}: {[s.qualified_name for s in parsed.symbols]}"
    return matches[0]


def import_of(parsed: ParsedFile, module: str) -> Import:
    matches = [i for i in parsed.imports if i.module == module]
    assert len(matches) == 1, f"{module}: {[i.module for i in parsed.imports]}"
    return matches[0]


# --- Python ------------------------------------------------------------------------

PYTHON = '''\
"""Module docstring."""
import os
import numpy as np
from app.core import security, config as cfg
from .models import User
from ..db import *

from sqlalchemy.orm import Session

router = APIRouter()


# Leading comment
@router.get("/users/{user_id}")
async def read_user(user_id: int, session: Session) -> User:
    """Docstring."""
    user = crud.get_user(session, user_id)
    if not user:
        raise HTTPException(404)
    return security.sanitize(user)


@app.route("/login", methods=["GET", "POST"])
def login():
    return render()


# unrelated comment

class UserService(BaseService, mixins.Audit):
    """A service."""

    timeout = 5

    def __init__(self, repo):
        self.repo = repo

    @staticmethod
    def create(data):  # trailing comment
        return User(**data)

    async def save(self, user):
        await self.repo.save(user)
        return self._log(user)

limit = 1  # note
def after_trailing_comment():
    pass
'''


@pytest.fixture(scope="module")
def python() -> ParsedFile:
    return parse_source(PYTHON, "python")


def test_python_imports(python: ParsedFile) -> None:
    assert import_of(python, "os") == Import("os", line=2)
    assert import_of(python, "numpy") == Import("numpy", alias="np", line=3)
    assert import_of(python, "app.core").names == ("security", "config")
    assert import_of(python, ".models").names == ("User",)
    assert import_of(python, "..db").names == ("*",)
    assert import_of(python, "sqlalchemy.orm").line == line_of(PYTHON, "from sqlalchemy")


def test_python_definition_ranges_include_comments_and_decorators(python: ParsedFile) -> None:
    read_user = symbol(python, "read_user")
    assert read_user.kind == SymbolKind.FUNCTION
    assert read_user.start_line == line_of(PYTHON, "# Leading comment")
    assert read_user.decl_line == line_of(PYTHON, "async def read_user")
    assert read_user.end_line == line_of(PYTHON, "return security.sanitize")
    assert read_user.signature.startswith("async def read_user(user_id: int, session: Session) -> User")

    # A comment separated by a blank line isn't attached.
    service = symbol(python, "UserService")
    assert service.start_line == line_of(PYTHON, "class UserService")
    assert service.end_line == line_of(PYTHON, "return self._log(user)")

    create = symbol(python, "UserService.create")
    assert create.start_line == line_of(PYTHON, "@staticmethod")

    # A trailing comment belongs to the statement on its line, not to the next definition.
    after = symbol(python, "after_trailing_comment")
    assert after.start_line == line_of(PYTHON, "def after_trailing_comment")


def test_python_classes_methods_bases_and_calls(python: ParsedFile) -> None:
    service = symbol(python, "UserService")
    assert service.kind == SymbolKind.CLASS
    assert service.bases == ("BaseService", "mixins.Audit")
    index = python.symbols.index(service)
    assert [m.qualified_name for m in python.members(index)] == [
        "UserService.__init__", "UserService.create", "UserService.save",
    ]
    save = symbol(python, "UserService.save")
    assert save.kind == SymbolKind.METHOD
    assert save.parent == "UserService"
    assert set(save.calls) == {"self.repo.save", "self._log"}
    assert set(symbol(python, "read_user").calls) == {"crud.get_user", "HTTPException", "security.sanitize"}
    assert [s.qualified_name for s in python.top_level()] == [
        "read_user", "login", "UserService", "after_trailing_comment",
    ]


def test_python_dependency_injection_counts_as_calls() -> None:
    source = (
        "@router.get('/me')\n"
        "def read_me(user=Depends(deps.get_current_user), db: Session = Security(get_db, scopes=['me'])):\n"
        "    return render(user)\n"
    )
    assert parse_source(source, "python").symbols[0].calls == (
        "render", "Depends", "deps.get_current_user", "Security", "get_db")


def test_python_routes_and_tags(python: ParsedFile) -> None:
    assert python.routes == [
        Route("GET", "/users/{user_id}", "read_user", line_of(PYTHON, "@router.get")),
        Route("GET,POST", "/login", "login", line_of(PYTHON, "@app.route")),
    ]
    assert python.tags == {"database", "http_routes"}
    assert not python.has_errors


# --- JavaScript ---------------------------------------------------------------------

JAVASCRIPT = """\
import express from 'express';
import { getUser, saveUser as save } from './db';
import * as path from 'node:path';
const mongoose = require('mongoose');

const app = express();

// Fetch one user
app.get('/users/:id', async (req, res) => {
  res.json(await getUser(req.params.id));
});

app.post('/users', createUser);

/**
 * Creates a user.
 */
export async function createUser(req, res) {
  const user = new User(req.body);
  await save(user);
  res.status(201).json(user);
}

export const formatName = (user) => `${user.first} ${user.last}`;

export class UserController extends BaseController {
  constructor(service) {
    super();
    this.service = service;
  }

  list() {
    return this.service.findAll();
  }
}

export default function () {
  return <UserCard user={null} />;
}
"""


@pytest.fixture(scope="module")
def javascript() -> ParsedFile:
    return parse_source(JAVASCRIPT, "javascript")


def test_javascript_imports_include_require(javascript: ParsedFile) -> None:
    assert import_of(javascript, "express").names == ("express",)
    assert import_of(javascript, "./db").names == ("getUser", "saveUser")
    assert import_of(javascript, "node:path").names == ("path",)
    assert import_of(javascript, "mongoose").line == line_of(JAVASCRIPT, "require('mongoose')")
    assert "database" in javascript.tags


def test_javascript_definitions(javascript: ParsedFile) -> None:
    create = symbol(javascript, "createUser")
    assert create.kind == SymbolKind.FUNCTION
    assert create.start_line == line_of(JAVASCRIPT, "/**")
    assert create.end_line == line_of(JAVASCRIPT, "res.status(201)") + 1
    assert {"User", "save", "res.status"} <= set(create.calls)

    assert symbol(javascript, "formatName").kind == SymbolKind.FUNCTION
    controller = symbol(javascript, "UserController")
    assert controller.bases == ("BaseController",)
    assert symbol(javascript, "UserController.constructor").kind == SymbolKind.METHOD
    assert symbol(javascript, "UserController.list").calls == ("this.service.findAll",)
    # Anonymous default exports are definitions; JSX components count as references.
    default = symbol(javascript, "default")
    assert (default.kind, default.signature) == (SymbolKind.FUNCTION, "export default function ()")
    assert default.start_line == line_of(JAVASCRIPT, "export default function")
    assert default.calls == ("UserCard",)


def test_anonymous_default_exports() -> None:
    arrow = parse_source("export default () => {\n  return 1;\n};\n", "typescript")
    assert [(s.name, s.kind, s.start_line, s.end_line) for s in arrow.symbols] == [
        ("default", SymbolKind.FUNCTION, 1, 3)]
    klass = parse_source("export default class extends Base {\n  run() {}\n}\n", "javascript")
    assert [(s.qualified_name, s.kind) for s in klass.symbols] == [
        ("default", SymbolKind.CLASS), ("default.run", SymbolKind.METHOD)]
    assert klass.symbols[0].bases == ("Base",)
    # A default-exported call or identifier is module code, not a definition.
    assert parse_source("export default defineConfig({ plugins: [] });\n", "typescript").symbols == []


def test_javascript_routes(javascript: ParsedFile) -> None:
    assert javascript.routes == [
        Route("GET", "/users/:id", None, line_of(JAVASCRIPT, "app.get(")),
        Route("POST", "/users", "createUser", line_of(JAVASCRIPT, "app.post(")),
    ]


# --- TypeScript ----------------------------------------------------------------------

TYPESCRIPT = """\
import type { Request } from 'express';
import { Injectable, Get, Controller } from '@nestjs/common';
import { PrismaClient } from '@prisma/client';

export interface Repo<T> extends Base, Other<T> {
  find(id: string): Promise<T>;
}

export type UserId = string;

export enum Role { Admin, User }

@Controller('users')
export class UsersController implements OnInit {
  constructor(private readonly service: UsersService) {}

  @Get(':id')
  findOne(id: string): Promise<User> {
    return this.service.findOne(id);
  }
}

namespace Utils {
  export function slug(s: string): string {
    return s.toLowerCase();
  }
}

declare function greet(name: string): void;
"""


@pytest.fixture(scope="module")
def typescript() -> ParsedFile:
    return parse_source(TYPESCRIPT, "typescript")


def test_typescript_definitions(typescript: ParsedFile) -> None:
    repo = symbol(typescript, "Repo")
    assert repo.kind == SymbolKind.INTERFACE
    assert repo.bases == ("Base", "Other")
    assert symbol(typescript, "UserId").kind == SymbolKind.TYPE
    assert symbol(typescript, "Role").kind == SymbolKind.ENUM

    controller = symbol(typescript, "UsersController")
    assert controller.start_line == line_of(TYPESCRIPT, "@Controller")
    assert controller.bases == ("OnInit",)
    find_one = symbol(typescript, "UsersController.findOne")
    assert find_one.kind == SymbolKind.METHOD
    assert find_one.start_line == line_of(TYPESCRIPT, "@Get(")

    # Functions in a namespace stay functions.
    slug = symbol(typescript, "Utils.slug")
    assert slug.kind == SymbolKind.FUNCTION
    assert slug.parent == "Utils"
    assert symbol(typescript, "Utils").kind == SymbolKind.MODULE
    assert symbol(typescript, "greet").kind == SymbolKind.FUNCTION


def test_typescript_imports_routes_and_tags(typescript: ParsedFile) -> None:
    assert import_of(typescript, "express").names == ("Request",)
    assert import_of(typescript, "@nestjs/common").names == ("Injectable", "Get", "Controller")
    assert typescript.routes == [Route("GET", ":id", "UsersController.findOne", line_of(TYPESCRIPT, "@Get("))]
    assert typescript.tags == {"database", "http_routes"}


def test_tsx_components() -> None:
    source = (
        "export function Card({ user }: Props) {\n"
        "  return <Avatar src={user.avatar}><Name value={user.name} /></Avatar>;\n"
        "}\n"
    )
    parsed = parse_source(source, "tsx")
    card = symbol(parsed, "Card")
    assert card.calls == ("Avatar", "Name")
    assert (card.start_line, card.end_line) == (1, 3)


# --- Go ------------------------------------------------------------------------------

GO = """\
package main

import (
\t"database/sql"
\t"fmt"
\tchi "github.com/go-chi/chi/v5"
)

// Server serves HTTP.
type Server struct {
\tdb *sql.DB
\tLogger
}

type Store interface {
\tio.Closer
\tGet(id string) (string, error)
}

type (
\tID   string
\tName string
)

// Handle writes a greeting.
func (s *Server) Handle(w http.ResponseWriter, r *http.Request) {
\tfmt.Fprintf(w, "hi %s", s.name())
}

func main() {
\tr := chi.NewRouter()
\tr.Get("/health", health)
\thttp.HandleFunc("GET /users/{id}", getUser)
\tlog.Fatal(http.ListenAndServe(":8080", r))
}
"""


@pytest.fixture(scope="module")
def go() -> ParsedFile:
    return parse_source(GO, "go")


def test_go_types(go: ParsedFile) -> None:
    server = symbol(go, "Server")
    assert server.kind == SymbolKind.STRUCT
    assert server.start_line == line_of(GO, "// Server serves")
    assert server.bases == ("Logger",)
    store = symbol(go, "Store")
    assert store.kind == SymbolKind.INTERFACE
    assert store.bases == ("io.Closer",)
    # Grouped type declarations get one symbol per spec, each with its own line.
    assert (symbol(go, "ID").start_line, symbol(go, "Name").start_line) == (line_of(GO, "ID   string"),
                                                                            line_of(GO, "Name string"))


def test_go_methods_calls_and_routes(go: ParsedFile) -> None:
    handle = symbol(go, "Server.Handle")
    assert handle.kind == SymbolKind.METHOD
    assert handle.parent == "Server"
    assert handle.container is None  # Go methods are declared outside the type
    assert handle.start_line == line_of(GO, "// Handle writes")
    assert set(handle.calls) == {"fmt.Fprintf", "s.name"}
    assert go.routes == [
        Route("GET", "/health", "health", line_of(GO, "r.Get(")),
        Route("GET", "/users/{id}", "getUser", line_of(GO, "http.HandleFunc(")),
    ]
    assert import_of(go, "github.com/go-chi/chi/v5").alias == "chi"
    assert go.tags == {"database", "http_routes"}


# --- Java ------------------------------------------------------------------------------

JAVA = """\
package com.example.users;

import java.util.List;
import org.springframework.web.bind.annotation.*;
import jakarta.persistence.Entity;

/** Users API. */
@RestController
@RequestMapping("/api/users")
public class UserController extends BaseController implements Auditable, Serializable {
    private final UserService service;

    public UserController(UserService service) {
        this.service = service;
    }

    // Gets one user.
    @GetMapping("/{id}")
    public User get(@PathVariable Long id) {
        return service.find(id).orElseThrow();
    }

    @PostMapping(value = "/create")
    public User create(@RequestBody User user) {
        return service.save(new User(user));
    }
}

interface Auditable extends Marker {
    void audit();
}

enum Status {
    ACTIVE, INACTIVE;

    String label() { return name().toLowerCase(); }
}
"""


@pytest.fixture(scope="module")
def java() -> ParsedFile:
    return parse_source(JAVA, "java")


def test_java_definitions(java: ParsedFile) -> None:
    controller = symbol(java, "UserController")
    assert controller.start_line == line_of(JAVA, "/** Users API. */")
    assert controller.bases == ("BaseController", "Auditable", "Serializable")
    constructor = symbol(java, "UserController.UserController")
    assert constructor.kind == SymbolKind.METHOD
    get = symbol(java, "UserController.get")
    assert get.start_line == line_of(JAVA, "// Gets one user.")
    assert {"service.find", "?.orElseThrow"} <= set(get.calls)
    assert {"service.save", "User"} <= set(symbol(java, "UserController.create").calls)
    assert symbol(java, "Auditable").bases == ("Marker",)
    assert symbol(java, "Auditable.audit").kind == SymbolKind.METHOD
    # Enum methods sit in enum_body_declarations.
    assert symbol(java, "Status.label").kind == SymbolKind.METHOD


def test_java_imports_routes_and_tags(java: ParsedFile) -> None:
    assert import_of(java, "java.util.List").names == ("List",)
    assert import_of(java, "org.springframework.web.bind.annotation").names == ("*",)
    assert java.routes == [
        Route("GET", "/{id}", "UserController.get", line_of(JAVA, "@GetMapping")),
        Route("POST", "/create", "UserController.create", line_of(JAVA, "@PostMapping")),
    ]
    assert java.tags == {"database", "http_routes"}


# --- Rust ------------------------------------------------------------------------------

RUST = """\
use std::collections::HashMap;
use crate::db::{self, Pool};
use sqlx::PgPool as Db;

/// A user.
#[derive(Debug, Clone)]
pub struct User {
    id: i64,
}

pub trait Repo: Send + Sync {
    fn get(&self, id: i64) -> Option<User>;
}

impl Repo for PgRepo {
    fn get(&self, id: i64) -> Option<User> {
        self.pool.fetch(id).ok()
    }
}

#[get("/users/{id}")]
async fn get_user(path: web::Path<i64>) -> impl Responder {
    HttpResponse::Ok().json(db::find(path.into_inner()))
}

pub fn app() -> Router {
    Router::new().route("/health", get(health))
}

mod tests {
    fn helper() {}
}

macro_rules! square {
    ($x:expr) => { $x * $x };
}
"""


@pytest.fixture(scope="module")
def rust() -> ParsedFile:
    return parse_source(RUST, "rust")


def test_rust_definitions(rust: ParsedFile) -> None:
    user = symbol(rust, "User")
    assert user.kind == SymbolKind.STRUCT
    # Doc comments end at column 0 of the next line; attributes attach too.
    assert (user.start_line, user.decl_line) == (line_of(RUST, "/// A user."), line_of(RUST, "pub struct User"))
    assert symbol(rust, "Repo").bases == ("Send", "Sync")
    assert symbol(rust, "Repo.get").kind == SymbolKind.METHOD

    impl = symbol(rust, "PgRepo")
    assert impl.kind == SymbolKind.IMPL
    assert impl.bases == ("Repo",)
    method = symbol(rust, "PgRepo.get")
    assert method.parent == "PgRepo"
    assert "self.pool.fetch" in method.calls

    get_user = symbol(rust, "get_user")
    assert get_user.start_line == line_of(RUST, '#[get("/users/{id}")]')
    assert {"HttpResponse.Ok", "db.find", "path.into_inner"} <= set(get_user.calls)
    assert symbol(rust, "tests.helper").kind == SymbolKind.FUNCTION
    assert symbol(rust, "square!").kind == SymbolKind.FUNCTION


def test_rust_imports_routes_and_tags(rust: ParsedFile) -> None:
    assert import_of(rust, "std::collections").names == ("HashMap",)
    assert import_of(rust, "crate::db").names == ("self", "Pool")
    assert import_of(rust, "sqlx") == Import("sqlx", ("PgPool",), alias="Db", line=3)
    assert rust.routes == [
        Route("GET", "/users/{id}", "get_user", line_of(RUST, '#[get("/users/{id}")]')),
        Route("GET", "/health", "health", line_of(RUST, ".route(")),
    ]
    assert rust.tags == {"database", "http_routes"}


# --- general -----------------------------------------------------------------------------

def test_unsupported_language_returns_empty_result() -> None:
    parsed = parse_source("SELECT 1;\n", "sql")
    assert parsed == ParsedFile(language="sql", supported=False)
    assert "sql" not in SUPPORTED_LANGUAGES


def test_syntax_errors_are_recovered_and_flagged() -> None:
    parsed = parse_source("def broken(:\n    pass\n\ndef fine():\n    return 1\n", "python")
    assert parsed.has_errors
    assert "fine" in [s.name for s in parsed.symbols]


def test_definitions_stay_within_the_file() -> None:
    for source, language in [(PYTHON, "python"), (JAVASCRIPT, "javascript"), (TYPESCRIPT, "typescript"),
                             (GO, "go"), (JAVA, "java"), (RUST, "rust")]:
        line_count = source.count("\n")
        for item in parse_source(source, language).symbols:
            assert 1 <= item.start_line <= item.decl_line <= item.end_line <= line_count, (language, item)


def test_parsing_from_threads_gives_identical_results() -> None:
    expected = parse_source(JAVA, "java")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: parse_source(JAVA, "java"), range(8)))
    assert all(result == expected for result in results)
