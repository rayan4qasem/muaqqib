"""Application settings loaded from the environment and an optional ``.env`` file.

All settings use the ``MUAQQIB_`` prefix except ``ANTHROPIC_API_KEY`` and the
``LANGFUSE_*`` keys, which keep the names their SDKs and most tooling already expect.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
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
    api_token: SecretStr | None = None
    """Bearer token the REST API requires on every endpoint but /health, when set."""
    ocr_recognizer: str | None = None
    """Fine-tuned Arabic OCR recognizer: a Hugging Face repo id or a local folder holding
    model.onnx and config.json. When set, its reading of a scan is the main text."""

    # Langfuse tracing (README section 9) is on only when both keys are set.
    langfuse_public_key: str | None = Field(default=None, alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(default=None, alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str | None = Field(default=None, alias="LANGFUSE_HOST")

    @field_validator(
        "anthropic_api_key",
        "api_token",
        "ocr_recognizer",
        "langfuse_public_key",
        "langfuse_secret_key",
        "langfuse_host",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        # `cp .env.example .env` leaves `ANTHROPIC_API_KEY=`: that means no key.
        return None if isinstance(value, str) and not value.strip() else value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, reading the environment once."""
    return Settings()
