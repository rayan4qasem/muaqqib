"""Application settings loaded from the environment and an optional ``.env`` file.

All settings use the ``MUAQQIB_`` prefix except ``ANTHROPIC_API_KEY``, which keeps
the name the Anthropic SDK and most tooling already expect.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Runtime configuration for Mu'aqqib."""

    model_config = SettingsConfigDict(
        env_prefix="MUAQQIB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    model: str = "claude-sonnet-5-5"
    log_level: LogLevel = "INFO"
    db_path: Path = Path("data/muaqqib.sqlite3")
    max_tokens_per_run: int = Field(default=200_000, gt=0)
    review_threshold: float = Field(default=0.7, ge=0.0, le=1.0)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, reading the environment once."""
    return Settings()
