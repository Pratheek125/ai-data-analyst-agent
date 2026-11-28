"""Application settings, loaded from environment variables and a `.env` file.

Why pydantic-settings?
- One typed, validated place for every config value (no `os.getenv` scattered
  around the codebase).
- API keys are `SecretStr`, so they are masked if a Settings object is ever
  printed or logged by accident.
- Tests can construct `Settings(...)` directly with overrides.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["fake", "openai", "anthropic", "gemini", "ollama"]

# Repository root (…/ai-data-analyst-agent). Used for default paths so the app
# works no matter which directory you launch it from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """All runtime configuration. Field names map to UPPER_CASE env vars."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated variables in .env
    )

    # --- LLM ---------------------------------------------------------------
    llm_provider: ProviderName = "fake"
    # Empty string means "use the provider's default model" (see llm/factory.py).
    llm_model: str = ""
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1500, gt=0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)

    openai_api_key: SecretStr | None = None
    # Local models: Ollama's OpenAI-compatible endpoint (no key needed). From inside
    # docker-compose use http://host.docker.internal:11434/v1 instead.
    ollama_base_url: str = "http://localhost:11434/v1"
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    # --- Code execution ----------------------------------------------------
    exec_timeout_seconds: float = Field(default=15.0, gt=0)
    exec_memory_limit_mb: int = Field(default=1024, gt=0)
    exec_max_result_rows: int = Field(default=500, gt=0)
    # Where generated code runs (Phase 3):
    #   auto       Docker if the sandbox image is built, else a local subprocess (with a warning)
    #   docker     always Docker; refuse to start without it
    #   subprocess always a local process (fast, but no network/file isolation)
    exec_backend: Literal["auto", "docker", "subprocess"] = "auto"
    exec_docker_image: str = "ai-analyst-sandbox:latest"
    exec_docker_cpus: float = Field(default=1.0, gt=0)
    exec_max_concurrent: int = Field(default=4, ge=1)  # code runs at once, server-wide
    # Folder for per-run temp folders (default: system temp). In docker-compose it
    # must exist at the SAME path on the host, because sandbox containers are
    # started through the host's Docker and mount it by host path.
    exec_work_dir: Path | None = None

    # --- Agent (Phase 2) ---------------------------------------------------
    # Strategy switches. Phase 4 compares answers with these on and off.
    agent_enable_planning: bool = True
    agent_max_attempts: int = Field(default=3, ge=1, le=5)  # 1 = no self-correction
    agent_max_steps: int = Field(default=4, ge=1, le=8)
    # Conversation memory: how much history goes into each prompt.
    agent_memory_full_turns: int = Field(default=4, ge=1)
    agent_memory_token_budget: int = Field(default=3000, ge=200)
    # Saved intermediate results (r1, r2, ...) kept per conversation.
    agent_max_artifacts: int = Field(default=8, ge=1)
    # Check that numbers in summaries come from the results; rewrite once, else warn.
    agent_verify_summary: bool = True

    # --- Rate limiting (Phase 3) -------------------------------------------
    rate_limit_enabled: bool = True
    rate_limit_ask_per_minute: int = Field(default=10, ge=1)  # /ask and /ask/single
    rate_limit_uploads_per_hour: int = Field(default=20, ge=1)
    # Only behind a reverse proxy you control: use X-Forwarded-For as the client IP.
    trust_proxy_headers: bool = False

    # --- Persistence (Phase 5) ---------------------------------------------
    # SQLAlchemy URL for conversation storage, e.g.
    # postgresql+psycopg://user:pass@postgres:5432/analyst. Empty = in memory.
    database_url: SecretStr | None = None

    # --- Observability (Phase 5) -------------------------------------------
    # Langfuse tracing is on only when both keys are set (https://langfuse.com).
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    # Prompts contain samples of users' data. False = send only metadata
    # (names, token counts, timings, success), never prompt or result text.
    langfuse_capture_content: bool = True
    app_environment: str = "development"  # shown in Langfuse, e.g. "production"

    # --- Database import (Phase 5) -----------------------------------------
    sql_import_enabled: bool = True
    sql_import_max_rows: int = Field(default=200_000, ge=1)
    sql_import_timeout_seconds: int = Field(default=30, ge=1)
    # Only for development: allow importing from localhost / private networks.
    # Never enable on a public server (it lets users reach internal services).
    sql_import_allow_private_hosts: bool = False

    # --- Uploads -----------------------------------------------------------
    upload_dir: Path = PROJECT_ROOT / "uploads"
    max_upload_mb: int = Field(default=50, gt=0)
    # Data retention (Phase 3): uploads, their saved results and conversations are
    # deleted this many hours after upload. 0 = keep forever.
    upload_ttl_hours: float = Field(default=24, ge=0)
    cleanup_interval_minutes: float = Field(default=10, gt=0)

    @field_validator("upload_dir")
    @classmethod
    def _resolve_relative_to_project(cls, value: Path) -> Path:
        """`UPLOAD_DIR=uploads` means <project root>/uploads, wherever you launch from."""
        return value if value.is_absolute() else PROJECT_ROOT / value


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read the environment once per process)."""
    return Settings()
