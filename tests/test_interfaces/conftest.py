from pathlib import Path

import pytest

from muaqqib.config import Settings
from muaqqib.storage.db import Store


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return Settings(_env_file=None, db_path=tmp_path / "muaqqib.sqlite3")


@pytest.fixture
def store(settings: Settings) -> Store:
    return Store(settings.db_path)
