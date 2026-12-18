"""Document in, validated object out: load, read, extract, validate."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from muaqqib.extraction.base import Extractor, ExtractorOutput
from muaqqib.guardrails.validators import DEFAULT_REVIEW_THRESHOLD, validate_payload
from muaqqib.ingest.loader import LoadedDocument, load_document
from muaqqib.ingest.ocr import OcrEngine, OcrResult, read_text
from muaqqib.schemas.document import ExtractedDocument, SourceInfo


@dataclass(frozen=True, slots=True)
class ExtractionRun:
    """The validated document plus everything needed to measure how it was made."""

    document: ExtractedDocument
    text: str
    ocr: OcrResult | None
    extraction: ExtractorOutput
    latency_ms: float

    @property
    def input_tokens(self) -> int:
        """Input tokens across OCR and extraction calls."""
        ocr = self.ocr.usage.input_tokens if self.ocr else 0
        return ocr + self.extraction.usage.input_tokens

    @property
    def output_tokens(self) -> int:
        """Output tokens across OCR and extraction calls."""
        ocr = self.ocr.usage.output_tokens if self.ocr else 0
        return ocr + self.extraction.usage.output_tokens


def extract_loaded(
    document: LoadedDocument,
    extractor: Extractor,
    ocr: OcrEngine | None = None,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
) -> ExtractionRun:
    """Run extraction on an already loaded document.

    Raises:
        OcrError: If the document needs OCR and it failed or no engine was given.
        ExtractionError: If the extractor produced no schema-valid payload.
    """
    started = time.perf_counter()
    text = read_text(document, ocr)
    output = extractor.extract(text.text)
    source = SourceInfo(
        name=document.name,
        sha256=document.sha256,
        media_type=document.media_type,
        ocr_engine=text.ocr.engine if text.ocr else None,
    )
    validated = validate_payload(
        output.payload,
        source=source,
        source_text=text.text,
        extractor=extractor.name,
        prompt=output.prompt,
        model=output.model,
        review_threshold=review_threshold,
        ocr_warnings=text.ocr.warnings if text.ocr else (),
        ocr_readings=text.ocr.readings if text.ocr else (),
    )
    latency_ms = (time.perf_counter() - started) * 1000
    return ExtractionRun(validated, text.text, text.ocr, output, latency_ms)


def extract_file(
    path: Path,
    extractor: Extractor,
    ocr: OcrEngine | None = None,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
) -> ExtractionRun:
    """Load ``path`` (PDF, image or text) and extract a validated document."""
    return extract_loaded(load_document(path), extractor, ocr, review_threshold)
