"""Programming-language detection and file categories.

The language drives parsing and chunking. The category is chunk metadata: it lets retrieval
tell source code apart from tests, docs, configuration, infrastructure and dependency manifests.
"""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import PurePosixPath


class FileCategory(StrEnum):
    SOURCE = "source"
    TEST = "test"
    DOCS = "docs"
    CONFIG = "config"
    INFRA = "infra"
    MANIFEST = "manifest"
    OTHER = "other"


_EXTENSION_LANGUAGE: dict[str, str] = {
    ".py": "python", ".pyi": "python", ".pyw": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript", ".tsx": "tsx",
    ".go": "go",
    ".java": "java",
    ".rs": "rust",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp",
    ".cs": "csharp", ".fs": "fsharp",
    ".rb": "ruby", ".php": "php", ".kt": "kotlin", ".kts": "kotlin", ".swift": "swift",
    ".scala": "scala", ".dart": "dart", ".lua": "lua", ".r": "r", ".jl": "julia",
    ".ex": "elixir", ".exs": "elixir", ".erl": "erlang", ".hs": "haskell", ".clj": "clojure",
    ".m": "objective-c", ".mm": "objective-c", ".zig": "zig", ".nim": "nim", ".sol": "solidity",
    ".vue": "vue", ".svelte": "svelte", ".astro": "astro",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss", ".sass": "sass", ".less": "less",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell", ".fish": "shell",
    ".ps1": "powershell", ".psm1": "powershell", ".bat": "batch", ".cmd": "batch",
    ".sql": "sql", ".graphql": "graphql", ".gql": "graphql", ".proto": "protobuf",
    ".md": "markdown", ".mdx": "markdown", ".markdown": "markdown", ".rst": "rst", ".txt": "text",
    ".adoc": "asciidoc",
    ".json": "json", ".jsonc": "json", ".json5": "json",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".ini": "ini", ".cfg": "ini", ".conf": "conf",
    ".xml": "xml", ".properties": "properties", ".env": "dotenv",
    ".gradle": "groovy", ".groovy": "groovy", ".tf": "terraform", ".hcl": "hcl",
    ".mako": "mako", ".j2": "jinja", ".jinja": "jinja", ".jinja2": "jinja", ".hbs": "handlebars",
    ".ipynb": "jupyter",
}

_FILENAME_LANGUAGE: dict[str, str] = {
    "dockerfile": "dockerfile", "containerfile": "dockerfile",
    "makefile": "makefile", "gnumakefile": "makefile",
    "jenkinsfile": "groovy", "vagrantfile": "ruby", "gemfile": "ruby", "rakefile": "ruby",
    "procfile": "procfile", "cmakelists.txt": "cmake",
    ".gitignore": "gitignore", ".dockerignore": "gitignore", ".gitattributes": "gitattributes",
    ".editorconfig": "ini",
}

_MANIFEST_NAMES = frozenset({
    "package.json", "pyproject.toml", "setup.py", "setup.cfg", "pipfile", "environment.yml",
    "environment.yaml", "cargo.toml", "go.mod", "go.work", "pom.xml", "build.gradle",
    "build.gradle.kts", "settings.gradle", "settings.gradle.kts", "gemfile", "composer.json",
    "mix.exs", "pubspec.yaml", "deno.json", "deno.jsonc", "project.clj", "build.sbt",
    "requirements.txt", "constraints.txt", "vcpkg.json", "conanfile.txt", "conanfile.py",
})
_MANIFEST_PATTERNS = (re.compile(r"^requirements[-_.\w]*\.(txt|in)$"), re.compile(r"\.(csproj|fsproj|vbproj)$"))

_INFRA_NAMES = frozenset({
    "dockerfile", "containerfile", "docker-compose.yml", "docker-compose.yaml", "compose.yml",
    "compose.yaml", ".gitlab-ci.yml", "jenkinsfile", "procfile", "makefile", "vagrantfile",
    "fly.toml", "render.yaml", "vercel.json", "netlify.toml", "app.yaml", "skaffold.yaml",
    "azure-pipelines.yml", ".travis.yml", "bitbucket-pipelines.yml", "nginx.conf",
})
_INFRA_DIRS = (".github/workflows/", ".circleci/", ".gitlab/", "k8s/", "kubernetes/", "helm/",
               "charts/", "deploy/", "deployment/", "terraform/", "infra/", ".devcontainer/")

_DOC_NAMES = frozenset({"readme", "changelog", "changes", "history", "contributing", "license",
                        "licence", "authors", "code_of_conduct", "security", "notice", "copying"})
_DOC_LANGUAGES = frozenset({"markdown", "rst", "text", "asciidoc"})
_CONFIG_LANGUAGES = frozenset({"json", "yaml", "toml", "ini", "conf", "xml", "properties", "dotenv",
                               "gitignore", "gitattributes"})

_TEST_DIR_SEGMENTS = frozenset({"test", "tests", "__tests__", "spec", "specs", "testing", "e2e"})
_TEST_FILE_PATTERNS = (
    re.compile(r"^test_.+\.py$"), re.compile(r"^.+_test\.(py|go)$"),
    re.compile(r"^.+\.(test|spec)\.[cm]?[jt]sx?$"), re.compile(r"^.+(Test|Tests|IT)\.(java|kt|cs)$"),
    re.compile(r"^conftest\.py$"), re.compile(r"^.+_spec\.rb$"),
)


_VERSION_PIN_FILES = frozenset({".python-version", ".nvmrc", ".node-version", ".ruby-version",
                                ".tool-versions", ".go-version", ".java-version", ".terraform-version"})


def detect_language(path: str) -> str:
    """Language of a repository path, or ``"unknown"``."""
    name = PurePosixPath(path).name
    lowered = name.lower()
    if lowered in _FILENAME_LANGUAGE:
        return _FILENAME_LANGUAGE[lowered]
    if lowered.startswith("dockerfile") or lowered.endswith(".dockerfile"):
        return "dockerfile"
    if lowered.startswith(".env"):
        return "dotenv"
    if lowered.startswith(".") and lowered.endswith("ignore"):
        return "gitignore"  # .npmignore, .prettierignore, .eslintignore, ...
    if lowered in _VERSION_PIN_FILES:
        return "text"
    suffix = PurePosixPath(lowered).suffix
    if not suffix and lowered.split(".", 1)[0] in _DOC_NAMES:
        return "text"  # LICENSE, README, CHANGELOG without an extension
    return _EXTENSION_LANGUAGE.get(suffix, "unknown")


def file_extension(path: str) -> str:
    return PurePosixPath(path).suffix.lower()


def classify_file(path: str, language: str | None = None) -> FileCategory:
    """Category of a repository path.

    Precedence: manifest > infra > test > docs > config > source. A ``vite.config.ts`` is
    config, a ``test_auth.py`` is a test, and a ``Dockerfile`` is infrastructure.
    """
    posix = PurePosixPath(path)
    name = posix.name.lower()
    language = language or detect_language(path)
    lowered_path = path.lower()

    if name in _MANIFEST_NAMES or any(p.search(name) for p in _MANIFEST_PATTERNS):
        return FileCategory.MANIFEST
    if (
        name in _INFRA_NAMES
        or name.startswith("dockerfile")
        or name.endswith(".dockerfile")
        or language in {"terraform", "hcl"}
        or any(lowered_path.startswith(d) or f"/{d}" in lowered_path for d in _INFRA_DIRS)
    ):
        return FileCategory.INFRA

    is_doc = language in _DOC_LANGUAGES
    is_config = language in _CONFIG_LANGUAGES
    dir_segments = {segment.lower() for segment in posix.parts[:-1]}
    in_test_dir = bool(dir_segments & _TEST_DIR_SEGMENTS)
    if not is_doc and not is_config and (in_test_dir or any(p.match(posix.name) for p in _TEST_FILE_PATTERNS)):
        return FileCategory.TEST

    # Dotfiles (.python-version, .nvmrc) are configuration even when they're plain text.
    # The doc-name rule (LICENSE.apache) applies only to files that aren't code: security.py is source.
    doc_named = language == "unknown" and name.split(".", 1)[0] in _DOC_NAMES
    if doc_named or (is_doc and not name.startswith(".")):
        return FileCategory.DOCS
    if is_config or name.startswith(".") or ".config." in name:
        return FileCategory.CONFIG
    if language == "unknown":
        return FileCategory.OTHER
    return FileCategory.SOURCE
