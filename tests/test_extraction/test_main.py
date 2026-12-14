import json
from pathlib import Path

import pytest

from muaqqib.config import get_settings
from muaqqib.extraction.__main__ import main
from tests.fakes import LETTER


@pytest.fixture(autouse=True)
def _no_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # ignore any developer .env
    get_settings.cache_clear()


def test_rules_run_prints_validated_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "letter.txt"
    path.write_text(LETTER, encoding="utf-8")
    assert main([str(path), "--rules"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["reference_number"] == "ت/٤٧/١٢٥٨"
    assert result["deadlines"][0]["act_by"] == "2025-12-21"


def test_claude_without_key_explains(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path / "x.txt")]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_errors_are_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path / "missing.txt"), "--rules"]) == 1
    assert "error:" in capsys.readouterr().err


def test_key_builds_live_clients(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    get_settings.cache_clear()
    path = tmp_path / "letter.txt"
    path.write_text(LETTER, encoding="utf-8")
    # --rules with a key still never calls the model for a text document.
    assert main([str(path), "--rules", "--record", str(tmp_path / "c")]) == 0
