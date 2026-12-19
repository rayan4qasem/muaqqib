from pathlib import Path

import pytest
from pydantic import ValidationError

from muaqqib.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (
        "ANTHROPIC_API_KEY",
        "MUAQQIB_MODEL",
        "MUAQQIB_LOG_LEVEL",
        "MUAQQIB_DB_PATH",
        "MUAQQIB_MAX_TOKENS_PER_RUN",
        "MUAQQIB_OCR_RECOGNIZER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # no stray .env from the developer's checkout
    get_settings.cache_clear()


def test_defaults_need_no_environment() -> None:
    settings = Settings()
    assert settings.anthropic_api_key is None
    assert settings.log_level == "INFO"
    assert settings.max_tokens_per_run == 200_000


def test_reads_prefixed_variables(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db = tmp_path / "x.sqlite3"
    monkeypatch.setenv("MUAQQIB_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("MUAQQIB_DB_PATH", str(db))
    settings = Settings()
    assert settings.log_level == "DEBUG"
    assert settings.db_path == db


def test_api_key_uses_standard_name_and_is_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-123")
    settings = Settings()
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-test-123"
    assert "sk-test-123" not in repr(settings)


def test_reads_dotenv_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("MUAQQIB_MODEL=claude-haiku-5-5\n", encoding="utf-8")
    assert Settings().model == "claude-haiku-5-5"


def test_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUAQQIB_LOG_LEVEL", "LOUD")
    with pytest.raises(ValidationError):
        Settings()


def test_fine_tuned_recognizer_is_off_unless_set(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().ocr_recognizer is None
    monkeypatch.setenv("MUAQQIB_OCR_RECOGNIZER", "")
    assert Settings().ocr_recognizer is None
    monkeypatch.setenv("MUAQQIB_OCR_RECOGNIZER", "models/parseq-arabic-ft2")
    assert Settings().ocr_recognizer == "models/parseq-arabic-ft2"


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_blank_secrets_from_the_example_env_file_mean_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("MUAQQIB_API_TOKEN", raising=False)
    example = Path(__file__).resolve().parents[1] / ".env.example"
    env = tmp_path / ".env"
    env.write_text(example.read_text("utf-8") + "\nMUAQQIB_API_TOKEN=   \n", "utf-8")
    settings = Settings(_env_file=env)
    assert settings.anthropic_api_key is None
    assert settings.api_token is None
