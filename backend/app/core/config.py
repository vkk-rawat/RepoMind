"""Environment-based configuration.

Settings are grouped by concern. Each group reads its own environment prefix
(``DATABASE_``, ``GITHUB_``, ``INGEST_``, ...) from the process environment and from
``backend/.env``. Values are validated once at startup.
"""

from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BACKEND_DIR / ".env"


def _settings_config(prefix: str) -> SettingsConfigDict:
    return SettingsConfigDict(
        env_prefix=prefix,
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )


def _split_csv(value: object) -> object:
    """Accept comma-separated strings for list settings (``a,b,c``)."""
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return value


# Excluded by default. Everything else (manifests, Dockerfiles, CI workflows, config files)
# is kept. Patterns use gitignore syntax and are matched against repository-relative paths.
DEFAULT_EXCLUDE_PATTERNS: tuple[str, ...] = (
    # Version control and dependency directories
    ".git/", ".svn/", ".hg/",
    "node_modules/", "bower_components/", "vendor/", ".venv/", "venv/", "virtualenv/",
    "site-packages/", ".pnpm-store/", ".yarn/cache/", ".yarn/unplugged/",
    # Build output and generated assets
    "dist/", "build/", "out/", "target/", ".next/", ".nuxt/", ".svelte-kit/", ".docusaurus/",
    ".turbo/", ".parcel-cache/", ".gradle/", "*.egg-info/", "coverage/", "htmlcov/",
    "*.min.js", "*.min.css", "*.map", "*.bundle.js", "*.chunk.js",
    # Caches
    "__pycache__/", ".pytest_cache/", ".mypy_cache/", ".ruff_cache/", ".tox/", ".nox/",
    ".hypothesis/", ".cache/", ".sass-cache/", ".eslintcache", ".coverage",
    # Lock files (the manifests they pin are kept)
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "bun.lock", "bun.lockb", "poetry.lock",
    "Pipfile.lock", "uv.lock", "pdm.lock", "Cargo.lock", "Gemfile.lock", "composer.lock",
    "go.sum", "packages.lock.json", "flake.lock",
    # Secrets. Listed by name rather than ".env.*" so that .env.example stays indexed:
    # GitIngest stores patterns in an unordered set, so "!" negations can't be used.
    ".env", ".env.local", ".env.*.local", ".env.development", ".env.dev", ".env.production",
    ".env.prod", ".env.staging", ".env.test", ".env.secret", ".envrc",
    "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa", "id_ed25519",
    # Compiled artifacts and binaries
    "*.pyc", "*.pyo", "*.pyd", "*.so", "*.dll", "*.dylib", "*.exe", "*.o", "*.obj", "*.a",
    "*.lib", "*.class", "*.jar", "*.war", "*.whl", "*.egg", "*.wasm", "*.bin",
    # Media, fonts, archives, data blobs
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp", "*.ico", "*.webp", "*.avif", "*.svg",
    "*.mp3", "*.mp4", "*.wav", "*.mov", "*.avi", "*.webm", "*.pdf",
    "*.woff", "*.woff2", "*.ttf", "*.otf", "*.eot",
    "*.zip", "*.tar", "*.gz", "*.tgz", "*.bz2", "*.xz", "*.7z", "*.rar",
    "*.db", "*.sqlite", "*.sqlite3", "*.parquet", "*.pkl", "*.pickle", "*.npy", "*.npz",
    "*.pt", "*.pth", "*.onnx", "*.safetensors", "*.h5",
    # Editor and OS noise
    ".idea/", ".vs/", ".DS_Store", "Thumbs.db", "desktop.ini", "*.swp", "*.swo", "*.log",
    "*.tmp", "*.bak",
    # Generated digests and terraform state
    "digest.txt", "*.tfstate", "*.tfstate.*",
)


class AppSettings(BaseSettings):
    model_config = _settings_config("APP_")

    env: Literal["development", "test", "production"] = "development"
    name: str = "RepoMind"
    log_level: str = "INFO"
    # JSON logs for production; human-readable console logs otherwise.
    log_json: bool = False
    data_dir: Path = BACKEND_DIR / "data"


class DatabaseSettings(BaseSettings):
    model_config = _settings_config("DATABASE_")

    url: str = "postgresql+asyncpg://repomind:repomind@127.0.0.1:5432/repomind"
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 10


class GitHubSettings(BaseSettings):
    model_config = _settings_config("GITHUB_")

    # Optional. Without a token the GitHub REST API allows 60 requests per hour per IP.
    token: SecretStr | None = None
    request_timeout_s: float = 20.0
    # Attempts per request, including the first.
    max_attempts: int = 3
    # First retry waits about this long; each further retry doubles it (capped at 20 s).
    retry_backoff_base_s: float = 1.0
    # Only public repositories are indexed until private-repository auth is added.
    allow_private: bool = False
    # Optional owner allow/deny lists (case-insensitive).
    allowed_owners: Annotated[list[str], NoDecode] = Field(default_factory=list)
    denied_owners: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # GitHub reports repository size (packed, including history) in KB.
    max_repo_size_mb: int = 500
    clone_timeout_s: int = 300

    _split = field_validator("allowed_owners", "denied_owners", mode="before")(_split_csv)


class IngestionSettings(BaseSettings):
    model_config = _settings_config("INGEST_")

    workspace_dir: Path = Path(tempfile.gettempdir()) / "repomind"
    max_file_size_kb: int = 1024
    max_files: int = 5000
    max_total_text_mb: int = 100
    # Checked-out working tree size (excluding .git).
    max_workspace_mb: int = 1024
    exclude_patterns: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_EXCLUDE_PATTERNS)
    )
    # Added on top of exclude_patterns, so the defaults don't need repeating.
    extra_exclude_patterns: Annotated[list[str], NoDecode] = Field(default_factory=list)

    _split = field_validator("exclude_patterns", "extra_exclude_patterns", mode="before")(_split_csv)

    @field_validator("exclude_patterns", "extra_exclude_patterns")
    @classmethod
    def _reject_negations(cls, patterns: list[str]) -> list[str]:
        negated = [p for p in patterns if p.startswith("!")]
        if negated:
            raise ValueError(f"negated exclude patterns are not supported: {negated}")
        return patterns

    @property
    def all_exclude_patterns(self) -> list[str]:
        return [*self.exclude_patterns, *self.extra_exclude_patterns]


class ChunkingSettings(BaseSettings):
    model_config = _settings_config("CHUNK_")

    # Sizes in tokens of the tiktoken encoding below.
    target_tokens: int = Field(default=800, ge=50)
    max_tokens: int = Field(default=1200, ge=50)
    overlap_tokens: int = Field(default=100, ge=0)
    tokenizer: str = "cl100k_base"

    @model_validator(mode="after")
    def _check_sizes(self) -> ChunkingSettings:
        if not self.overlap_tokens < self.target_tokens <= self.max_tokens:
            raise ValueError("chunk sizes must satisfy overlap_tokens < target_tokens <= max_tokens")
        return self


EmbeddingProvider = Literal["huggingface", "openai_compatible", "ollama"]


class EmbeddingSettings(BaseSettings):
    model_config = _settings_config("EMBEDDING_")

    # huggingface: a local sentence-transformers model. openai_compatible: any OpenAI-style
    # /embeddings API (OpenAI, Together, Jina, vLLM, ...). ollama: an Ollama server.
    provider: EmbeddingProvider = "huggingface"
    model: str = "BAAI/bge-small-en-v1.5"
    # Vector size. Detected from the model when unset; must match the model when set.
    # OpenAI text-embedding-3 models can be shortened by setting it.
    dimension: int | None = Field(default=None, ge=1)
    # openai_compatible: API base URL (https://api.openai.com/v1). ollama: server URL.
    base_url: str | None = None
    api_key: SecretStr | None = None
    # Longest input in model tokens; longer chunks are embedded truncated (and flagged).
    # Unset: the model's own limit for huggingface, 8191 for openai_compatible and 2048 for
    # ollama. Hosted providers are measured with tiktoken cl100k, an approximation for
    # non-OpenAI models: leave a margin below the provider's real limit.
    max_input_tokens: int | None = Field(default=None, ge=16)
    batch_size: int = Field(default=32, ge=1)
    # Batches in flight at once. Raise it for hosted providers; a local model gains nothing.
    concurrency: int = Field(default=1, ge=1, le=16)
    # Prefixes for queries and for indexed text. Unset: the model's documented prefixes
    # (BGE, E5, nomic-embed-text, mxbai-embed-large), else none. An empty string disables.
    # Changing the document prefix requires a full reindex.
    query_instruction: str | None = None
    document_instruction: str | None = None
    device: str = "cpu"
    request_timeout_s: float = 60.0
    # Attempts per batch for hosted providers, including the first; backoff doubles.
    max_attempts: int = Field(default=5, ge=1)
    retry_backoff_base_s: float = 1.0
    # Embeddings are cached in Redis by model and text.
    cache_enabled: bool = True
    cache_ttl_s: int = 30 * 24 * 3600


class QdrantSettings(BaseSettings):
    model_config = _settings_config("QDRANT_")

    url: str = "http://127.0.0.1:6333"
    api_key: SecretStr | None = None
    # Collections are named <prefix>__<provider>__<model>__<dimension>.
    collection_prefix: str = Field(default="repomind", pattern=r"^[a-z0-9][a-z0-9_-]{0,40}$")
    timeout_s: int = 30
    upsert_batch_size: int = Field(default=128, ge=1)
    # Keep dense vectors on disk (memory-mapped) instead of in RAM, for large collections.
    on_disk: bool = False


class RedisSettings(BaseSettings):
    model_config = _settings_config("REDIS_")

    # The embedding cache. Also the Celery broker unless WORKER_BROKER_URL is set.
    url: str = "redis://127.0.0.1:6379/0"


class WorkerSettings(BaseSettings):
    model_config = _settings_config("WORKER_")

    broker_url: str | None = None
    # A job that runs longer is stopped: soft limit first (clean failure), then hard.
    job_soft_time_limit_s: int = 3600
    job_time_limit_s: int = 3900
    # A running job whose heartbeat is older than this is considered abandoned.
    heartbeat_timeout_s: int = 300


class Settings(BaseSettings):
    model_config = _settings_config("")

    app: AppSettings = Field(default_factory=AppSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    github: GitHubSettings = Field(default_factory=GitHubSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    worker: WorkerSettings = Field(default_factory=WorkerSettings)


@lru_cache
def get_settings() -> Settings:
    return Settings()
