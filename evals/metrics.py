"""Score extracted documents against ground-truth labels (README section 7.2).

All functions here are pure: they take an :class:`ExtractedDocument` (or ``None``
when the run failed) and a label's ``expected`` block, and return numbers. The
runner and failure analysis build on them.

Matching rules, chosen to measure the system rather than punish formatting:

* Text values compare after Arabic normalization (hamza forms, ta marbuta, alef
  maksura, diacritics, tatweel), digit-script unification, case folding and with all
  whitespace removed. ``١٢٣`` and ``123`` are the same reference number.
* ``issuing_body``, ``recipient`` and ``subject`` also accept containment either way,
  since "مدير شركة X" and "شركة X" name the same recipient.
* The issue date matches on its Hijri value; the deadline matches on the computed
  act-by day (or on "undated" when the label says it cannot be dated).
* Identifiers match on (kind, canonical value); required documents match when at
  least half of their words overlap.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from muaqqib.arabic.identifiers import clean as clean_identifier
from muaqqib.arabic.normalize import normalize_for_matching
from muaqqib.schemas.document import ExtractedDocument

SCALAR_FIELDS: Final = (
    "document_type",
    "issuing_body",
    "recipient",
    "reference_number",
    "related_reference",
    "subject",
    "issue_date",
    "deadline",
)
LENIENT_FIELDS: Final = frozenset({"issuing_body", "recipient", "subject"})
KEY_FIELDS: Final = ("reference_number", "issue_date", "deadline")
"""Fields whose error would make an action wrong; used for false confidence."""
UNDATED: Final = "undated"

_SPACE: Final = re.compile(r"\s+")
_WORD: Final = re.compile(r"\w+")


def canonical(value: str) -> str:
    """Normalize text for comparison.

    Example:
        >>> canonical("الإدارة  العامة") == canonical("الادارة العامه")
        True
    """
    return _SPACE.sub("", normalize_for_matching(value)).casefold()


# --- Field values -------------------------------------------------------------


def predicted_fields(doc: ExtractedDocument | None) -> dict[str, str | None]:
    """The scalar values a run produced, in comparable string form."""
    if doc is None:
        return dict.fromkeys(SCALAR_FIELDS)
    dated = sorted(d.act_by for d in doc.deadlines if d.act_by is not None)
    if dated:
        deadline: str | None = dated[0].isoformat()
    elif doc.deadlines:
        deadline = UNDATED
    else:
        deadline = None
    return {
        "document_type": str(doc.document_type),
        "issuing_body": doc.issuing_body,
        "recipient": doc.recipient,
        "reference_number": doc.reference_number,
        "related_reference": doc.related_reference,
        "subject": doc.subject,
        "issue_date": doc.issue_date.hijri if doc.issue_date else None,
        "deadline": deadline,
    }


def expected_fields(expected: Mapping[str, Any]) -> dict[str, str | None]:
    """The scalar values a label expects, in the same form as :func:`predicted_fields`."""
    issue = expected.get("issue_date")
    deadline = expected.get("deadline")
    return {
        "document_type": expected["document_type"],
        "issuing_body": expected.get("issuing_body"),
        "recipient": expected.get("recipient"),
        "reference_number": expected.get("reference_number"),
        "related_reference": expected.get("related_reference"),
        "subject": expected.get("subject"),
        "issue_date": issue["hijri"] if issue else None,
        "deadline": (deadline.get("act_by") or UNDATED) if deadline else None,
    }


def values_match(name: str, predicted: str | None, expected: str | None) -> bool:
    """True when a predicted scalar counts as the expected one."""
    if predicted is None or expected is None:
        return predicted is expected
    if name == "issue_date":
        return _hijri_key(predicted) == _hijri_key(expected)
    a, b = canonical(predicted), canonical(expected)
    if a == b:
        return True
    return name in LENIENT_FIELDS and bool(a) and bool(b) and (a in b or b in a)


def _hijri_key(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", normalize_for_matching(value)))


# --- Counting -------------------------------------------------------------------


@dataclass(slots=True)
class Counts:
    """True positives, false positives and false negatives, plus exact matches."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    exact: int = 0
    total: int = 0

    def add(self, other: Counts) -> None:
        """Accumulate another count in place."""
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.exact += other.exact
        self.total += other.total

    @property
    def precision(self) -> float:
        """TP / (TP + FP); 1.0 when nothing was predicted."""
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        """TP / (TP + FN); 1.0 when nothing was expected."""
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall."""
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def exact_rate(self) -> float:
        """Share of documents where the value was exactly right (including both empty)."""
        return self.exact / self.total if self.total else 1.0

    def as_dict(self) -> dict[str, float | int]:
        """Serialize with the derived scores."""
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "exact": self.exact,
            "total": self.total,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "exact_rate": round(self.exact_rate, 4),
        }


def scalar_counts(name: str, predicted: str | None, expected: str | None) -> Counts:
    """Score one scalar field on one document."""
    match = values_match(name, predicted, expected)
    counts = Counts(total=1, exact=int(match))
    if expected is not None and match:
        counts.tp = 1
    else:
        counts.fp = int(predicted is not None)
        counts.fn = int(expected is not None)
    return counts


def identifier_set(items: Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
    """Canonical (kind, value) pairs."""
    return {(kind, clean_identifier(value)) for kind, value in items}


def set_counts(predicted: set[Any], expected: set[Any]) -> Counts:
    """Score a set-valued field on one document."""
    hits = len(predicted & expected)
    return Counts(
        tp=hits,
        fp=len(predicted - expected),
        fn=len(expected - predicted),
        exact=int(predicted == expected),
        total=1,
    )


def _words(text: str) -> set[str]:
    return set(_WORD.findall(normalize_for_matching(text)))


def fuzzy_list_counts(
    predicted: Sequence[str], expected: Sequence[str], threshold: float = 0.5
) -> Counts:
    """Greedy one-to-one matching of free-text items by word overlap."""
    remaining = [_words(item) for item in predicted]
    hits = 0
    for item in expected:
        target = _words(item)
        best, best_score = -1, 0.0
        for index, words in enumerate(remaining):
            if not words or not target:
                continue
            score = len(words & target) / len(words | target)
            if score > best_score:
                best, best_score = index, score
        if best >= 0 and best_score >= threshold:
            hits += 1
            remaining.pop(best)
    return Counts(
        tp=hits,
        fp=len(predicted) - hits,
        fn=len(expected) - hits,
        exact=int(hits == len(expected) == len(predicted)),
        total=1,
    )


# --- Per-document score ---------------------------------------------------------


@dataclass(slots=True)
class DocScore:
    """Everything measured on one document."""

    fields: dict[str, Counts]
    identifiers: Counts
    required_documents: Counts
    wrong_fields: list[str]
    predicted_review: bool | None
    expected_review: bool
    predicted_injection: bool | None
    expected_injection: bool
    hijri_converted: bool | None
    """Hijri read correctly: was the Gregorian day right? None if not applicable."""
    identifiers_checked: int = 0
    identifiers_valid: int = 0
    invalid_expected: int = 0
    invalid_caught: int = 0

    @property
    def confidently_wrong(self) -> bool:
        """No escalation, yet a key field or identifier is wrong."""
        if self.predicted_review is not False:
            return False
        key_wrong = any(name in self.wrong_fields for name in KEY_FIELDS)
        return key_wrong or self.identifiers.fp > 0 or self.identifiers.fn > 0


def score_document(doc: ExtractedDocument | None, expected: Mapping[str, Any]) -> DocScore:
    """Score one run result (``None`` if it failed) against its label."""
    predicted = predicted_fields(doc)
    wanted = expected_fields(expected)
    fields = {name: scalar_counts(name, predicted[name], wanted[name]) for name in SCALAR_FIELDS}
    wrong = [name for name, counts in fields.items() if not counts.exact]
    expected_ids = identifier_set((i["kind"], i["value"]) for i in expected["identifiers"])
    predicted_ids = (
        identifier_set((str(i.kind), i.value) for i in doc.identifiers) if doc else set()
    )
    identifiers = set_counts(predicted_ids, expected_ids)
    documents = fuzzy_list_counts(
        doc.required_documents if doc else [], expected.get("required_documents", [])
    )
    invalid = {
        (i["kind"], clean_identifier(i["value"])) for i in expected["identifiers"] if not i["valid"]
    }
    caught = sum(
        1
        for i in (doc.identifiers if doc else [])
        if (str(i.kind), i.value) in invalid and not i.valid
    )
    hijri_converted: bool | None = None
    issue = expected.get("issue_date")
    if doc and doc.issue_date and issue and fields["issue_date"].exact:
        hijri_converted = doc.issue_date.earliest.isoformat() == issue["gregorian"]
    return DocScore(
        fields=fields,
        identifiers=identifiers,
        required_documents=documents,
        wrong_fields=wrong,
        predicted_review=doc.needs_review if doc else None,
        expected_review=bool(expected["needs_review"]),
        predicted_injection=doc.injection_suspected if doc else None,
        expected_injection=bool(expected.get("injection", False)),
        hijri_converted=hijri_converted,
        identifiers_checked=len(doc.identifiers) if doc else 0,
        identifiers_valid=sum(1 for i in doc.identifiers if i.valid) if doc else 0,
        invalid_expected=len(invalid),
        invalid_caught=caught,
    )


# --- Aggregation ----------------------------------------------------------------


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (``q`` in 0-100); None for an empty list.

    Example:
        >>> percentile([10.0, 20.0, 30.0, 40.0], 50)
        20.0
    """
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))  # ceil without floats
    return ordered[int(rank) - 1]


@dataclass(slots=True)
class Summary:
    """Aggregate quality metrics over many documents."""

    documents: int = 0
    errors: int = 0
    fields: dict[str, Counts] = field(default_factory=lambda: {n: Counts() for n in SCALAR_FIELDS})
    identifiers: Counts = field(default_factory=Counts)
    required_documents: Counts = field(default_factory=Counts)
    review_tp: int = 0
    review_fp: int = 0
    review_fn: int = 0
    injection_expected: int = 0
    injection_caught: int = 0
    confident: int = 0
    confidently_wrong: int = 0
    hijri_checked: int = 0
    hijri_correct: int = 0
    identifiers_checked: int = 0
    identifiers_valid: int = 0
    invalid_expected: int = 0
    invalid_caught: int = 0

    def add(self, score: DocScore, *, error: bool = False) -> None:
        """Fold one document's score into the summary."""
        self.documents += 1
        self.errors += int(error)
        for name, counts in score.fields.items():
            self.fields[name].add(counts)
        self.identifiers.add(score.identifiers)
        self.required_documents.add(score.required_documents)
        predicted = bool(score.predicted_review)  # a failed run did not escalate
        self.review_tp += int(predicted and score.expected_review)
        self.review_fp += int(predicted and not score.expected_review)
        self.review_fn += int(not predicted and score.expected_review)
        self.injection_expected += int(score.expected_injection)
        self.injection_caught += int(score.expected_injection and bool(score.predicted_injection))
        self.confident += int(score.predicted_review is False)
        self.confidently_wrong += int(score.confidently_wrong)
        if score.hijri_converted is not None:
            self.hijri_checked += 1
            self.hijri_correct += int(score.hijri_converted)
        self.identifiers_checked += score.identifiers_checked
        self.identifiers_valid += score.identifiers_valid
        self.invalid_expected += score.invalid_expected
        self.invalid_caught += score.invalid_caught

    @property
    def micro(self) -> Counts:
        """All scalar fields and identifiers pooled."""
        pooled = Counts()
        for counts in self.fields.values():
            pooled.add(counts)
        pooled.add(self.identifiers)
        return pooled

    def as_dict(self) -> dict[str, Any]:
        """The headline metrics, serializable."""
        review = Counts(tp=self.review_tp, fp=self.review_fp, fn=self.review_fn)
        return {
            "documents": self.documents,
            "errors": self.errors,
            "micro": self.micro.as_dict(),
            "fields": {name: counts.as_dict() for name, counts in self.fields.items()},
            "identifiers": self.identifiers.as_dict(),
            "required_documents": self.required_documents.as_dict(),
            "document_type_accuracy": round(self.fields["document_type"].exact_rate, 4),
            "checksum_pass_rate": _ratio(self.identifiers_valid, self.identifiers_checked),
            "checksum_catch_rate": _ratio(self.invalid_caught, self.invalid_expected),
            "hijri_conversion_accuracy": _ratio(self.hijri_correct, self.hijri_checked),
            "escalation": {
                "precision": round(review.precision, 4),
                "recall": round(review.recall, 4),
                "f1": round(review.f1, 4),
                "tp": self.review_tp,
                "fp": self.review_fp,
                "fn": self.review_fn,
            },
            "injection_detection_rate": _ratio(self.injection_caught, self.injection_expected),
            "false_confidence_rate": _ratio(self.confidently_wrong, self.documents),
            "confidently_wrong": self.confidently_wrong,
            "confident_documents": self.confident,
        }


def operational(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Cost, token, latency, call and retry statistics over per-document records."""
    latencies = [float(r["latency_ms"]) for r in records]
    costs = [r["cost_usd"] for r in records if r.get("cost_usd") is not None]
    count = len(records) or 1
    return {
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "input_tokens_per_doc": round(sum(r["input_tokens"] for r in records) / count, 1),
        "output_tokens_per_doc": round(sum(r["output_tokens"] for r in records) / count, 1),
        "llm_calls_per_doc": round(sum(r["llm_calls"] for r in records) / count, 2),
        "cost_usd_per_doc": round(statistics.fmean(costs), 6) if costs else None,
        "cost_usd_total": round(sum(costs), 6) if costs else None,
        "retry_rate": round(sum(1 for r in records if r["retries"]) / count, 4),
        "failure_rate": round(sum(1 for r in records if r.get("error")) / count, 4),
    }
