"""Get text out of scans and PDFs (README section 5.7).

Claude vision is the primary engine. Tesseract (``ara+eng``) is the fallback and the
benchmark the evals compare against. Both produce a plain transcription so that the
extraction step always works on text, and so that every extracted value can be
checked against the text it supposedly came from.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from muaqqib.agent.prompts import Prompt, load_prompt
from muaqqib.arabic.bidi import strip_bidi_controls
from muaqqib.ingest.loader import LoadedDocument, SourceKind
from muaqqib.llm import LLMClient, LLMRequest, Usage, image_block, pdf_block, text_block

_TESSERACT_TIMEOUT_S: Final = 120


def _tesseract_env() -> dict[str, str]:
    """The environment for a Tesseract run: one OpenMP thread unless the caller chose.

    Tesseract's OpenMP threads spin while they wait. With several pages read at once
    (concurrent API or MCP requests) they starve each other: four parallel runs on a
    one-second page were still going after 90 seconds. One thread per process keeps
    each run at its single-run speed, and processes give the parallelism.
    """
    return {**os.environ, "OMP_THREAD_LIMIT": os.environ.get("OMP_THREAD_LIMIT", "1")}


class OcrError(RuntimeError):
    """The engine could not produce a transcription."""


@dataclass(frozen=True, slots=True)
class OcrResult:
    """A transcription and what it cost."""

    text: str
    engine: str
    usage: Usage
    latency_ms: float
    model: str | None = None
    prompt: str | None = None
    warnings: tuple[str, ...] = ()
    """Problems the engine noticed in its own reading, such as two engines disagreeing."""
    readings: tuple[str, ...] = ()
    """Each engine's own transcription when several were merged into ``text``; empty
    for a single engine. Validation checks key values against them
    (:mod:`muaqqib.guardrails.ocr_agreement`)."""


class OcrEngine(Protocol):
    """Anything that can transcribe a PDF or image document."""

    @property
    def name(self) -> str:
        """A short engine label recorded with every result."""
        ...

    def transcribe(self, document: LoadedDocument) -> OcrResult:
        """Return the document's text in logical reading order."""
        ...


class ClaudeVisionOcr:
    """Transcribe with Claude vision, following the versioned ``ocr`` prompt."""

    def __init__(self, client: LLMClient, model: str, prompt: Prompt | None = None) -> None:
        """Use ``client`` and ``model``; defaults to the latest ``ocr`` prompt."""
        self.client = client
        self.model = model
        self.prompt = prompt or load_prompt("ocr")

    @property
    def name(self) -> str:
        """Engine label."""
        return "claude-vision"

    def transcribe(self, document: LoadedDocument) -> OcrResult:
        """Send the page(s) to the model and return its verbatim transcription.

        Raises:
            OcrError: If the document is text, or the model returned nothing.
        """
        if document.kind is SourceKind.PDF:
            page = pdf_block(document.data)
        elif document.kind is SourceKind.IMAGE:
            page = image_block(document.data, document.media_type)
        else:
            msg = f"{document.name}: text documents do not need OCR"
            raise OcrError(msg)
        request = LLMRequest(
            model=self.model,
            system=self.prompt.text,
            content=(page, text_block("Transcribe this document.")),
            max_tokens=16_000,
            purpose="ocr",
        )
        response = self.client.complete(request)
        text = response.text.strip()
        if not text:
            msg = f"{document.name}: the model returned an empty transcription"
            raise OcrError(msg)
        return OcrResult(
            text, self.name, response.usage, response.latency_ms, response.model, self.prompt.ref
        )


class TesseractOcr:
    """Transcribe with the local ``tesseract`` binary (and ``pdftoppm`` for PDFs)."""

    def __init__(self, languages: str = "ara+eng", binary: str = "tesseract") -> None:
        """Use the given Tesseract language packs and executable."""
        self.languages = languages
        self.binary = binary

    @property
    def name(self) -> str:
        """Engine label."""
        return f"tesseract-{self.languages}"

    @staticmethod
    def available(binary: str = "tesseract") -> bool:
        """True if the Tesseract executable is on ``PATH``."""
        return shutil.which(binary) is not None

    def _run(self, image: Path) -> str:
        executable = shutil.which(self.binary)
        if executable is None:
            msg = f"{self.binary} is not installed"
            raise OcrError(msg)
        try:
            completed = subprocess.run(  # noqa: S603 - fixed argv, no shell
                [executable, str(image), "stdout", "-l", self.languages, "--psm", "6"],
                capture_output=True,
                check=False,
                timeout=_TESSERACT_TIMEOUT_S,
                env=_tesseract_env(),
            )
        except subprocess.SubprocessError as exc:
            msg = f"tesseract did not finish: {exc}"
            raise OcrError(msg) from exc
        if completed.returncode != 0:
            msg = f"tesseract failed: {completed.stderr.decode(errors='replace').strip()}"
            raise OcrError(msg)
        # Tesseract sprinkles LRM/RLM marks around mixed-direction runs; they are
        # rendering hints, not content, and would break matching downstream.
        return strip_bidi_controls(completed.stdout.decode("utf-8", errors="replace"))

    def _pdf_pages(self, pdf: Path, out_dir: Path) -> list[Path]:
        executable = shutil.which("pdftoppm")
        if executable is None:
            msg = "pdftoppm (poppler-utils) is needed to OCR PDFs with Tesseract"
            raise OcrError(msg)
        try:
            subprocess.run(  # noqa: S603 - fixed argv, no shell
                [executable, "-r", "300", "-png", str(pdf), str(out_dir / "page")],
                capture_output=True,
                check=True,
                timeout=_TESSERACT_TIMEOUT_S,
            )
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode(errors="replace").strip() if exc.stderr else ""
            msg = f"pdftoppm could not read the PDF: {detail or exc.returncode}"
            raise OcrError(msg) from exc
        except subprocess.TimeoutExpired as exc:
            msg = f"pdftoppm timed out after {_TESSERACT_TIMEOUT_S}s"
            raise OcrError(msg) from exc
        return sorted(out_dir.glob("page*.png"))

    def transcribe(self, document: LoadedDocument) -> OcrResult:
        """Run Tesseract on each page and join the results.

        Raises:
            OcrError: If the document is text, or a tool is missing or fails.
        """
        if document.kind is SourceKind.TEXT:
            msg = f"{document.name}: text documents do not need OCR"
            raise OcrError(msg)
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="muaqqib-ocr-") as tmp:
            workdir = Path(tmp)
            source = workdir / ("input.pdf" if document.kind is SourceKind.PDF else "input")
            source.write_bytes(document.data)
            pages = (
                self._pdf_pages(source, workdir) if document.kind is SourceKind.PDF else [source]
            )
            text = "\n\f\n".join(self._run(page).strip() for page in pages)
        latency_ms = (time.perf_counter() - started) * 1000
        return OcrResult(text, self.name, Usage(), latency_ms)


@dataclass(frozen=True, slots=True)
class DocumentText:
    """The text extraction works on, and how it was obtained."""

    text: str
    ocr: OcrResult | None


def read_text(document: LoadedDocument, engine: OcrEngine | None) -> DocumentText:
    """Return a document's text, running OCR only when the source needs it.

    Raises:
        OcrError: If the document needs OCR and no engine was given.
    """
    if document.text is not None:
        return DocumentText(document.text, None)
    if engine is None:
        msg = f"{document.name} is a {document.kind} and needs an OCR engine"
        raise OcrError(msg)
    result = engine.transcribe(document)
    return DocumentText(result.text, result)
