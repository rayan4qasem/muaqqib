"""The extractor interface shared by the Claude and rule-based extractors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from muaqqib.llm import Usage
from muaqqib.schemas.document import ExtractionPayload


class ExtractionError(RuntimeError):
    """Extraction produced no usable payload."""

    def __init__(self, message: str, *, category: str) -> None:
        """Record a failure category for failure analysis (README section 7.3)."""
        super().__init__(message)
        self.category = category


@dataclass(frozen=True, slots=True)
class ExtractorOutput:
    """A schema-valid payload and the cost of producing it."""

    payload: ExtractionPayload
    usage: Usage
    latency_ms: float
    calls: int
    retries: int = 0
    model: str | None = None
    prompt: str | None = None


class Extractor(Protocol):
    """Anything that turns document text into an :class:`ExtractionPayload`."""

    @property
    def name(self) -> str:
        """A short label recorded with every result."""
        ...

    def extract(self, text: str) -> ExtractorOutput:
        """Extract fields from ``text``.

        Raises:
            ExtractionError: If no schema-valid payload could be produced.
        """
        ...
