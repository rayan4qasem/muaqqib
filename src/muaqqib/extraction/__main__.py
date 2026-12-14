"""Extract one document and print the validated result as JSON.

A minimal entry point until the Typer CLI arrives in Phase 5.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from muaqqib.config import get_settings
from muaqqib.extraction.base import ExtractionError, Extractor
from muaqqib.extraction.claude import ClaudeExtractor
from muaqqib.extraction.pipeline import extract_file
from muaqqib.extraction.rules import RuleExtractor
from muaqqib.ingest.loader import UnsupportedDocumentError
from muaqqib.ingest.ocr import ClaudeVisionOcr, OcrEngine, OcrError, TesseractOcr
from muaqqib.llm import (
    AnthropicClient,
    BudgetedClient,
    LLMClient,
    LLMError,
    RecordingClient,
    TokenBudget,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m muaqqib.extraction", description=__doc__)
    parser.add_argument("path", type=Path, help="PDF, image or text file")
    parser.add_argument(
        "--rules", action="store_true", help="use the rule-based extractor (no API key needed)"
    )
    parser.add_argument(
        "--ocr",
        choices=["auto", "claude", "tesseract"],
        default="auto",
        help="OCR engine for PDFs and images (auto: Claude if a key is set)",
    )
    parser.add_argument(
        "--record", type=Path, default=None, help="cache model responses in this directory"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run extraction from the command line; return a process exit code."""
    args = _parser().parse_args(argv)
    settings = get_settings()
    client: LLMClient | None = None
    if settings.anthropic_api_key is not None:
        client = AnthropicClient(settings.anthropic_api_key.get_secret_value())
        if args.record is not None:
            client = RecordingClient(client, args.record)
        client = BudgetedClient(client, TokenBudget(settings.max_tokens_per_run))
    elif not args.rules or args.ocr == "claude":
        sys.stderr.write(
            "ANTHROPIC_API_KEY is not set; use --rules (and --ocr tesseract for scans) "
            "to run without a model.\n"
        )
        return 2
    extractor: Extractor = (
        ClaudeExtractor(client, settings.model)
        if client is not None and not args.rules
        else RuleExtractor()
    )
    ocr: OcrEngine = (
        ClaudeVisionOcr(client, settings.model)
        if client is not None and args.ocr != "tesseract"
        else TesseractOcr()
    )
    try:
        run = extract_file(args.path, extractor, ocr, settings.review_threshold)
    except (ExtractionError, OcrError, LLMError, UnsupportedDocumentError, OSError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    sys.stdout.write(run.document.model_dump_json(indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
