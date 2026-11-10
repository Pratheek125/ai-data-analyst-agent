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

ProviderName = Literal["fake", "openai", "anthropic", "gemini"]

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
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    # --- Code execution ----------------------------------------------------
    exec_timeout_seconds: float = Field(default=15.0, gt=0)
    exec_memory_limit_mb: int = Field(default=1024, gt=0)
    exec_max_result_rows: int = Field(default=500, gt=0)

    # --- Uploads -----------------------------------------------------------
    upload_dir: Path = PROJECT_ROOT / "uploads"
    max_upload_mb: int = Field(default=50, gt=0)

    @field_validator("upload_dir")
    @classmethod
    def _resolve_relative_to_project(cls, value: Path) -> Path:
        """`UPLOAD_DIR=uploads` means <project root>/uploads, wherever you launch from."""
        return value if value.is_absolute() else PROJECT_ROOT / value


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read the environment once per process)."""
    return Settings()
