"""Confidence thresholds that turn uncertainty into escalation (README section 8).

The validated document already caps the model's self-reported confidence wherever
validation found a problem (see :mod:`muaqqib.guardrails.validators`). These helpers
decide what that confidence allows the agent to do.

Example:
    >>> gate = ConfidenceGate(threshold=0.7)
    >>> gate.allows({"deadlines": 0.9}, "deadlines")
    True
    >>> gate.allows({"deadlines": 0.6}, "deadlines")
    False
    >>> gate.weakest({"dates": 0.9, "deadlines": 0.6}, ["dates", "deadlines"])
    ('deadlines', 0.6)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from muaqqib.guardrails.validators import DEFAULT_REVIEW_THRESHOLD


@dataclass(frozen=True, slots=True)
class ConfidenceGate:
    """A single threshold below which a field may not drive an action on its own."""

    threshold: float = DEFAULT_REVIEW_THRESHOLD

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            msg = f"threshold must be between 0 and 1, got {self.threshold}"
            raise ValueError(msg)

    def allows(self, confidence: Mapping[str, float], field: str) -> bool:
        """True when ``field`` is at or above the threshold. A missing field is 0."""
        return confidence.get(field, 0.0) >= self.threshold

    def weakest(self, confidence: Mapping[str, float], fields: Iterable[str]) -> tuple[str, float]:
        """The lowest-confidence field among ``fields``, and its value.

        Raises:
            ValueError: If ``fields`` is empty.
        """
        scored = [(name, confidence.get(name, 0.0)) for name in fields]
        if not scored:
            msg = "no fields to compare"
            raise ValueError(msg)
        return min(scored, key=lambda pair: pair[1])


def overall(confidence: Mapping[str, float]) -> float:
    """Mean confidence over all fields, rounded for reports; 0 when there are none.

    Example:
        >>> overall({"a": 0.9, "b": 0.8})
        0.85
    """
    if not confidence:
        return 0.0
    return round(sum(confidence.values()) / len(confidence), 4)
