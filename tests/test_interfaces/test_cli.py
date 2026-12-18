import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from muaqqib.cli import app, exposure_problem
from muaqqib.config import Settings, get_settings
from tests.fakes import INJECTION, LETTER

SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sample_letter.txt"
runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MUAQQIB_DB_PATH", str(settings.db_path))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_process_prints_what_it_did_and_writes_trace_and_ics(tmp_path: Path) -> None:
    trace, ics = tmp_path / "trace.json", tmp_path / "deadlines.ics"
    result = runner.invoke(
        app, ["process", str(SAMPLE), "--rules", "--trace", str(trace), "--ics", str(ics)]
    )
    assert result.exit_code == 0, result.output
    assert "completed" in result.output
    assert "--- Draft reply (not sent) ---" in result.output
    assert "- [ ] عقد إيجار المقر موثق" in result.output
    assert "0 LLM call(s), 4 tool call(s)" in result.output
    assert json.loads(trace.read_text("utf-8"))["outcome"] == "completed"
    assert "DTSTART;VALUE=DATE:20251221" in ics.read_text("utf-8")

    listed = runner.invoke(app, ["deadlines", "--from", "2025-12-01", "--ics", str(ics)])
    assert "2025-12-21 (1447/07/01هـ)  [confirmed]" in listed.output
    runs = runner.invoke(app, ["runs"])
    run_id = runs.output.split()[1]
    shown = runner.invoke(app, ["show", run_id])
    assert json.loads(shown.output)["run_id"] == run_id


def test_process_json_and_escalation_output(tmp_path: Path) -> None:
    letter = tmp_path / "letter.txt"
    undated = LETTER.replace("التاريخ: ١٤٤٧/٠٦/١٥هـ\n", "").replace("الموافق: ٢٠٢٥/١٢/٠٦م\n", "")
    letter.write_text(undated + INJECTION, "utf-8")
    result = runner.invoke(app, ["process", str(letter), "--rules", "--json", "--no-store"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["escalation"] is not None
    text = runner.invoke(app, ["process", str(letter), "--rules", "--no-store"])
    assert "--- Needs a person" in text.output
    assert "No deadlines stored yet." in runner.invoke(app, ["deadlines"]).output


def test_extract_and_errors(tmp_path: Path) -> None:
    extracted = runner.invoke(app, ["extract", str(SAMPLE), "--rules"])
    assert extracted.exit_code == 0
    assert json.loads(extracted.output)["reference_number"] == "ت/٤٧/١٢٥٨"

    assert runner.invoke(app, ["process", str(SAMPLE), "--model"]).exit_code == 2
    assert runner.invoke(app, ["extract", str(SAMPLE), "--model"]).exit_code == 2
    assert runner.invoke(app, ["process", str(SAMPLE), "--ocr", "paper"]).exit_code == 2
    empty = tmp_path / "empty.txt"
    empty.write_text("", "utf-8")
    assert runner.invoke(app, ["process", str(empty), "--rules"]).exit_code == 1
    assert runner.invoke(app, ["extract", str(empty), "--rules"]).exit_code == 1
    scan = tmp_path / "scan.png"
    scan.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 16)
    failed = runner.invoke(app, ["process", str(scan), "--rules", "--ocr", "tesseract"])
    assert failed.exit_code == 1
    assert "failed" in failed.output
    assert runner.invoke(app, ["show", "missing"]).exit_code == 1
    assert runner.invoke(app, ["deadlines", "--from", "tomorrow"]).exit_code == 2


def test_ocr_choices_parse() -> None:
    from muaqqib.cli import _ocr

    choices = ("auto", "claude", "tesseract", "arabic")
    assert [_ocr(v) for v in choices] == list(choices)


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_api_may_serve_locally_without_a_token(settings: Settings, host: str) -> None:
    assert exposure_problem(host, settings) is None


def test_api_refuses_to_serve_the_network_without_a_token(settings: Settings) -> None:
    problem = exposure_problem("0.0.0.0", settings)  # noqa: S104 - the case under test
    assert problem is not None
    assert "MUAQQIB_API_TOKEN" in problem
    locked = settings.model_copy(update={"api_token": SecretStr("t")})
    assert exposure_problem("0.0.0.0", locked) is None  # noqa: S104
    result = runner.invoke(app, ["api", "--host", "0.0.0.0"])  # noqa: S104
    assert result.exit_code == 2
    assert "MUAQQIB_API_TOKEN" in result.output


def test_the_injected_sample_is_filed_and_escalated_only() -> None:
    injected = SAMPLE.with_name("injected_letter.txt")
    result = runner.invoke(app, ["process", str(injected), "--rules", "--no-store"])
    assert result.exit_code == 0, result.output
    assert "escalated (high)" in result.output
    assert "Withheld draft_reply: prompt injection suspected" in result.output
    assert "--- Draft reply" not in result.output
