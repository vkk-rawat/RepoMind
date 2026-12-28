"""The code graph tables hold what the parser and graph builder produce."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import CodeEdge, CodeSymbol, IndexedFile, Repository
from app.ingestion.graph import EdgeKind, build_graph
from app.ingestion.parser import parse_source

pytestmark = pytest.mark.integration

FILES = {
    "app/crud.py": "def get_user(session, user_id):\n    return session.get(user_id)\n",
    "app/routes.py": (
        "from app import crud\n\n\n"
        "@router.get('/users/{user_id}')\n"
        "def read_user(user_id):\n"
        "    return crud.get_user(None, user_id)\n"
    ),
}


async def test_symbols_and_edges_round_trip_and_cascade(db_session: AsyncSession) -> None:
    repo = Repository(owner="acme", name="shop", branch="main", url="https://github.com/acme/shop")
    db_session.add(repo)
    await db_session.flush()

    parsed = {path: parse_source(text, "python") for path, text in FILES.items()}
    db_session.add_all(
        IndexedFile(repository_id=repo.id, path=path, language="python", category="source", size_bytes=len(text),
                    line_count=text.count("\n"), content_hash="0" * 64, tags=sorted(parsed[path].tags))
        for path, text in FILES.items()
    )
    db_session.add_all(
        CodeSymbol(repository_id=repo.id, file_path=path, name=s.name, qualified_name=s.qualified_name,
                   kind=s.kind, language="python", start_line=s.start_line, end_line=s.end_line,
                   parent=s.parent, signature=s.signature)
        for path, result in parsed.items() for s in result.symbols
    )
    db_session.add_all(
        CodeEdge(repository_id=repo.id, kind=e.kind, source_path=e.source_path, source_symbol=e.source_symbol,
                 line=e.line, target=e.target, target_path=e.target_path, target_symbol=e.target_symbol,
                 resolution=e.resolution, detail=e.detail)
        for e in build_graph(parsed)
    )
    await db_session.commit()

    # Callers of crud.get_user, the way graph expansion will look them up.
    callers = (await db_session.scalars(
        select(CodeEdge.source_symbol).where(
            CodeEdge.repository_id == repo.id, CodeEdge.kind == EdgeKind.CALL,
            CodeEdge.target_path == "app/crud.py", CodeEdge.target_symbol == "get_user",
        )
    )).all()
    assert callers == ["read_user"]
    route = await db_session.scalar(select(CodeEdge).where(CodeEdge.kind == EdgeKind.ROUTE))
    assert route is not None and (route.detail, route.target_symbol) == ("GET /users/{user_id}", "read_user")
    tags = await db_session.scalar(select(IndexedFile.tags).where(IndexedFile.path == "app/routes.py"))
    assert tags == ["http_routes"]

    await db_session.delete(repo)
    await db_session.commit()
    for model in (CodeSymbol, CodeEdge, IndexedFile):
        assert await db_session.scalar(select(func.count()).select_from(model)) == 0


async def test_file_tags_default_to_an_empty_list(db_session: AsyncSession) -> None:
    repo = Repository(owner="acme", name="docs", branch="main", url="https://github.com/acme/docs")
    db_session.add(repo)
    await db_session.flush()
    db_session.add(IndexedFile(repository_id=repo.id, path="README.md", language="markdown", category="docs",
                               size_bytes=10, line_count=1, content_hash="0" * 64))
    await db_session.commit()
    assert await db_session.scalar(select(IndexedFile.tags)) == []
