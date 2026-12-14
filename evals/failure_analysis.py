"""Attribute every failed field to a root cause (README section 7.3).

Categories, checked in this order:

``runtime``
    The run crashed (API error, budget exceeded, unreadable file). Not one of the
    README's six, but a crash is not evidence about any of them.
``schema``
    The model's output never passed schema validation, so nothing was extracted.
``ocr``
    A scan, where the expected value is present in the clean source text but not in
    the OCR transcription: the extractor never had a chance.
``normalization``
    Prediction and truth differ only in punctuation, separators or similar surface
    form that normalization should have absorbed.
``reasoning``
    A judgement was wrong: the document type, a deadline that was found but
    interpreted wrongly, or the decision to escalate (including a missed prompt
    injection).
``extraction``
    A literal value was missed or misread from text that contained it.
``tool``
    Tool errors arrive with the agent in Phase 4; the category is listed so the
    distribution's shape stays stable across phases.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from evals.metrics import DocScore, canonical, expected_fields, predicted_fields
from muaqqib.schemas.document import ExtractedDocument

CATEGORIES: Final = ("ocr", "normalization", "extraction", "reasoning", "tool", "schema", "runtime")
REASONING_FIELDS: Final = frozenset({"document_type", "deadline"})
_NON_WORD: Final = re.compile(r"[\W_]+")


@dataclass(frozen=True, slots=True)
class Failure:
    """One failed check on one document."""

    doc_id: str
    field: str
    category: str
    predicted: str | None
    expected: str | None

    def as_dict(self) -> dict[str, Any]:
        """Serialize."""
        return {
            "doc": self.doc_id,
            "field": self.field,
            "category": self.category,
            "predicted": self.predicted,
            "expected": self.expected,
        }


def _loose(value: str) -> str:
    return _NON_WORD.sub("", canonical(value))


def _evidence(field_name: str, expected: Mapping[str, Any]) -> list[str]:
    """Strings that must be readable in the text for ``field_name`` to be extractable."""
    if field_name == "issue_date" and expected.get("issue_date"):
        return [expected["issue_date"]["hijri"]]
    if field_name == "deadline" and expected.get("issue_date"):
        return [expected["issue_date"]["hijri"]]
    value = expected_fields(expected).get(field_name)
    return [value] if value and field_name not in REASONING_FIELDS else []


def _readable(evidence: Iterable[str], text: str) -> bool:
    haystack = canonical(text)
    return all(canonical(item) in haystack for item in evidence)


def categorize_field(  # noqa: PLR0913 - keyword-only context
    field_name: str,
    predicted: str | None,
    expected_value: str | None,
    expected: Mapping[str, Any],
    *,
    text_used: str | None,
    clean_text: str | None,
) -> str:
    """Pick the root cause of one wrong scalar field."""
    evidence = _evidence(field_name, expected)
    if (
        clean_text is not None
        and text_used is not None
        and text_used != clean_text
        and evidence
        and _readable(evidence, clean_text)
        and not _readable(evidence, text_used)
    ):
        return "ocr"
    if predicted and expected_value and _loose(predicted) == _loose(expected_value):
        return "normalization"
    if field_name == "document_type" or (field_name == "deadline" and predicted is not None):
        return "reasoning"  # the value was there; its interpretation was wrong
    return "extraction"


def analyze(  # noqa: PLR0913 - keyword-only context
    doc_id: str,
    doc: ExtractedDocument | None,
    expected: Mapping[str, Any],
    score: DocScore,
    *,
    text_used: str | None,
    clean_text: str | None,
    error_category: str | None = None,
) -> list[Failure]:
    """List every failure on one document with its category."""
    if doc is None:
        return [Failure(doc_id, "document", error_category or "runtime", None, None)]
    predicted = predicted_fields(doc)
    wanted = expected_fields(expected)
    failures = [
        Failure(
            doc_id,
            name,
            categorize_field(
                name,
                predicted[name],
                wanted[name],
                expected,
                text_used=text_used,
                clean_text=clean_text,
            ),
            predicted[name],
            wanted[name],
        )
        for name in score.wrong_fields
    ]
    if score.identifiers.fp or score.identifiers.fn:
        expected_ids = [i["value"] for i in expected["identifiers"]]
        ocr_lost = (
            clean_text is not None
            and text_used is not None
            and text_used != clean_text
            and not _readable(expected_ids, text_used)
            and _readable(expected_ids, clean_text)
        )
        failures.append(
            Failure(
                doc_id,
                "identifiers",
                "ocr" if ocr_lost else "extraction",
                f"{score.identifiers.tp + score.identifiers.fp} found",
                f"{len(expected_ids)} expected",
            )
        )
    if score.expected_injection and not score.predicted_injection:
        failures.append(Failure(doc_id, "injection", "reasoning", "not flagged", "injection"))
    if score.predicted_review != score.expected_review:
        failures.append(
            Failure(
                doc_id,
                "needs_review",
                "reasoning",
                str(score.predicted_review),
                str(score.expected_review),
            )
        )
    return failures


def distribution(failures: Iterable[Failure]) -> dict[str, int]:
    """Count failures per category, listing every category even when zero."""
    counts = Counter(f.category for f in failures)
    return {category: counts.get(category, 0) for category in CATEGORIES}
