"""Extraction: document text in, :class:`~muaqqib.schemas.document.ExtractedDocument` out.

Run it on a file::

    uv run python -m muaqqib.extraction letter.pdf            # Claude (needs a key)
    uv run python -m muaqqib.extraction letter.txt --rules    # no model at all
"""

from muaqqib.extraction.base import ExtractionError, Extractor, ExtractorOutput
from muaqqib.extraction.claude import ClaudeExtractor
from muaqqib.extraction.pipeline import ExtractionRun, extract_file, extract_loaded
from muaqqib.extraction.rules import RuleExtractor

__all__ = [
    "ClaudeExtractor",
    "ExtractionError",
    "ExtractionRun",
    "Extractor",
    "ExtractorOutput",
    "RuleExtractor",
    "extract_file",
    "extract_loaded",
]
