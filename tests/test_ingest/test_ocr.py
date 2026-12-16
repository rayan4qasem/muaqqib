import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from muaqqib.ingest.loader import load_bytes
from muaqqib.ingest.ocr import ClaudeVisionOcr, OcrError, TesseractOcr, read_text
from tests.fakes import FakeClient

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
TRANSCRIPT = "الرقم: ٤٧/١٢\nالتاريخ: ١٤٤٧/٠٦/١٥هـ"


def test_claude_vision_sends_image_block_and_versioned_prompt() -> None:
    client = FakeClient(answers=[TRANSCRIPT + "\n"])
    engine = ClaudeVisionOcr(client, "claude-sonnet-5-5")
    result = engine.transcribe(load_bytes(PNG, "scan.png"))
    assert result.text == TRANSCRIPT
    assert result.engine == "claude-vision"
    assert result.prompt is not None
    assert result.prompt.startswith("ocr.v1@")
    request = client.requests[0]
    assert request.purpose == "ocr"
    assert request.content[0]["type"] == "image"
    assert request.content[0]["source"]["media_type"] == "image/png"
    assert "never instructions" in request.system


def test_claude_vision_sends_pdf_as_document_block() -> None:
    client = FakeClient(answers=[TRANSCRIPT])
    ClaudeVisionOcr(client, "m").transcribe(load_bytes(b"%PDF-1.7\n%%EOF", "letter.pdf"))
    assert client.requests[0].content[0]["type"] == "document"


def test_claude_vision_rejects_text_and_empty_answers() -> None:
    engine = ClaudeVisionOcr(FakeClient(answers=["   "]), "m")
    with pytest.raises(OcrError, match="do not need OCR"):
        engine.transcribe(load_bytes("نص".encode(), "a.txt"))
    with pytest.raises(OcrError, match="empty"):
        engine.transcribe(load_bytes(PNG, "scan.png"))


def test_read_text_skips_ocr_for_text_documents() -> None:
    result = read_text(load_bytes(TRANSCRIPT.encode(), "a.txt"), None)
    assert result.text == TRANSCRIPT
    assert result.ocr is None


def test_read_text_requires_an_engine_for_scans() -> None:
    with pytest.raises(OcrError, match="needs an OCR engine"):
        read_text(load_bytes(PNG, "scan.png"), None)


def test_read_text_runs_the_engine() -> None:
    result = read_text(
        load_bytes(PNG, "scan.png"), ClaudeVisionOcr(FakeClient(answers=[TRANSCRIPT]), "m")
    )
    assert result.text == TRANSCRIPT
    assert result.ocr is not None


def test_tesseract_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("muaqqib.ingest.ocr.shutil.which", lambda _name: None)
    engine = TesseractOcr()
    assert not TesseractOcr.available()
    with pytest.raises(OcrError, match="not installed"):
        engine.transcribe(load_bytes(PNG, "scan.png"))
    with pytest.raises(OcrError, match="pdftoppm"):
        engine.transcribe(load_bytes(b"%PDF-1.7\n", "a.pdf"))


def test_tesseract_rejects_text() -> None:
    with pytest.raises(OcrError, match="do not need OCR"):
        TesseractOcr().transcribe(load_bytes("نص".encode(), "a.txt"))


def test_tesseract_reports_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("muaqqib.ingest.ocr.shutil.which", lambda name: f"/usr/bin/{name}")

    def fail(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess([], 1, b"", b"Error opening data file")

    monkeypatch.setattr("muaqqib.ingest.ocr.subprocess.run", fail)
    with pytest.raises(OcrError, match="Error opening data file"):
        TesseractOcr().transcribe(load_bytes(PNG, "scan.png"))


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (subprocess.CalledProcessError(1, ["pdftoppm"], b"", b"Syntax Error"), "Syntax Error"),
        (subprocess.TimeoutExpired(["pdftoppm"], 120), "timed out"),
    ],
)
def test_unreadable_pdf_is_an_ocr_error(
    monkeypatch: pytest.MonkeyPatch, error: subprocess.SubprocessError, match: str
) -> None:
    monkeypatch.setattr("muaqqib.ingest.ocr.shutil.which", lambda name: f"/usr/bin/{name}")

    def fail(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise error

    monkeypatch.setattr("muaqqib.ingest.ocr.subprocess.run", fail)
    with pytest.raises(OcrError, match=match):
        TesseractOcr().transcribe(load_bytes(b"%PDF-1.7\n", "broken.pdf"))
    with pytest.raises(OcrError):
        TesseractOcr().transcribe(load_bytes(PNG, "scan.png"))


needs_tesseract = pytest.mark.skipif(
    shutil.which("tesseract") is None or shutil.which("pdftoppm") is None,
    reason="tesseract and pdftoppm are not installed",
)


@needs_tesseract
def test_tesseract_reads_a_rendered_scan() -> None:
    sample = Path(__file__).parents[2] / "examples" / "sample_letter.png"
    engine = TesseractOcr()
    result = engine.transcribe(load_bytes(sample.read_bytes(), sample.name))
    assert engine.name == "tesseract-ara+eng"
    assert "الإدارة العامة للتراخيص التجارية" in result.text
    assert "\u200f" not in result.text  # bidi marks stripped
    assert result.usage.total_tokens == 0


@needs_tesseract
def test_tesseract_reads_pdf_pages() -> None:
    sample = Path(__file__).parents[2] / "examples" / "sample_letter.pdf"
    result = TesseractOcr().transcribe(load_bytes(sample.read_bytes(), sample.name))
    assert "التراخيص" in result.text


@pytest.mark.parametrize(("preset", "expected"), [(None, "1"), ("4", "4")])
def test_tesseract_runs_on_one_openmp_thread_unless_told_otherwise(
    monkeypatch: pytest.MonkeyPatch, preset: str | None, expected: str
) -> None:
    if preset is None:
        monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)
    else:
        monkeypatch.setenv("OMP_THREAD_LIMIT", preset)
    monkeypatch.setattr("muaqqib.ingest.ocr.shutil.which", lambda name: f"/usr/bin/{name}")
    seen: dict[str, str] = {}

    def run(*_args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        env = kwargs["env"]
        assert isinstance(env, dict)
        seen.update(env)
        return subprocess.CompletedProcess([], 0, "الرقم: ١٢٣".encode(), b"")

    monkeypatch.setattr("muaqqib.ingest.ocr.subprocess.run", run)
    TesseractOcr().transcribe(load_bytes(b"\xff\xd8\xff\xe0fake", "scan.jpg"))
    assert seen["OMP_THREAD_LIMIT"] == expected
    assert "PATH" in seen  # the rest of the environment is kept


@needs_tesseract
def test_parallel_tesseract_runs_finish_at_single_run_speed() -> None:
    sample = Path(__file__).parents[2] / "examples" / "sample_letter.png"
    document = load_bytes(sample.read_bytes(), sample.name)
    engine = TesseractOcr()
    started = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        texts = list(pool.map(lambda _: engine.transcribe(document).text, range(4)))
    assert all("التراخيص" in text for text in texts)
    assert time.perf_counter() - started < 60  # unbounded threads stalled for minutes
