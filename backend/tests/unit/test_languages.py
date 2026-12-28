from __future__ import annotations

import pytest

from app.ingestion.languages import FileCategory, classify_file, detect_language, file_extension


@pytest.mark.parametrize(
    ("path", "language"),
    [
        ("src/app.py", "python"),
        ("web/App.tsx", "tsx"),
        ("web/index.ts", "typescript"),
        ("web/main.mjs", "javascript"),
        ("cmd/server/main.go", "go"),
        ("src/main/java/App.java", "java"),
        ("src/lib.rs", "rust"),
        ("Dockerfile", "dockerfile"),
        ("docker/Dockerfile.prod", "dockerfile"),
        ("api.dockerfile", "dockerfile"),
        ("Makefile", "makefile"),
        (".gitignore", "gitignore"),
        (".prettierignore", "gitignore"),
        (".env.example", "dotenv"),
        (".python-version", "text"),
        ("LICENSE", "text"),
        ("README", "text"),
        ("docs/guide.md", "markdown"),
        ("build.gradle", "groovy"),
        ("notebooks/eda.ipynb", "jupyter"),
        ("data/blob.xyz", "unknown"),
        ("bin/tool", "unknown"),
    ],
)
def test_detect_language(path: str, language: str) -> None:
    assert detect_language(path) == language


@pytest.mark.parametrize(
    ("path", "category"),
    [
        ("src/auth/service.py", FileCategory.SOURCE),
        ("web/src/App.tsx", FileCategory.SOURCE),
        ("tests/test_auth.py", FileCategory.TEST),
        ("src/auth/service_test.go", FileCategory.TEST),
        ("web/src/App.test.tsx", FileCategory.TEST),
        ("src/test/java/AppTest.java", FileCategory.TEST),
        ("backend/tests/conftest.py", FileCategory.TEST),
        ("tests/fixtures/data.json", FileCategory.CONFIG),  # data files in test dirs aren't tests
        ("tests/README.md", FileCategory.DOCS),
        ("README.md", FileCategory.DOCS),
        ("docs/architecture.rst", FileCategory.DOCS),
        ("LICENSE", FileCategory.DOCS),
        ("LICENSE.apache", FileCategory.DOCS),
        ("SECURITY.md", FileCategory.DOCS),
        ("CHANGELOG.md", FileCategory.DOCS),
        # Code that happens to share a name with a doc file is still code.
        ("backend/app/core/security.py", FileCategory.SOURCE),
        ("src/history.ts", FileCategory.SOURCE),
        ("lib/license.rs", FileCategory.SOURCE),
        ("package.json", FileCategory.MANIFEST),
        ("backend/pyproject.toml", FileCategory.MANIFEST),
        ("requirements-dev.txt", FileCategory.MANIFEST),
        ("go.mod", FileCategory.MANIFEST),
        ("app/build.gradle.kts", FileCategory.MANIFEST),
        ("src/App.csproj", FileCategory.MANIFEST),
        ("Dockerfile", FileCategory.INFRA),
        ("docker-compose.yml", FileCategory.INFRA),
        (".github/workflows/ci.yml", FileCategory.INFRA),
        ("deploy/k8s/service.yaml", FileCategory.INFRA),
        ("infra/main.tf", FileCategory.INFRA),
        ("tsconfig.json", FileCategory.CONFIG),
        ("vite.config.ts", FileCategory.CONFIG),
        (".env.example", FileCategory.CONFIG),
        (".python-version", FileCategory.CONFIG),
        (".gitignore", FileCategory.CONFIG),
        ("data/blob.xyz", FileCategory.OTHER),
    ],
)
def test_classify_file(path: str, category: FileCategory) -> None:
    assert classify_file(path) == category


def test_file_extension_is_lowercased() -> None:
    assert file_extension("src/Module.PY") == ".py"
    assert file_extension("Makefile") == ""
