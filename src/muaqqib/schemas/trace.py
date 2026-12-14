"""The record every agent run leaves behind (README section 9).

A :class:`RunTrace` holds no identity numbers: everything is passed through
:mod:`muaqqib.guardrails.pii` before it is stored here (README section 8, PII).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_FROZEN = ConfigDict(frozen=True)


class Outcome(StrEnum):
    """How a run ended."""

    COMPLETED = "completed"
    """Every planned action ran; nothing needs a person."""
    COMPLETED_WITH_ESCALATION = "completed_with_escalation"
    """Actions ran, and a person was asked to look at something."""
    ESCALATED = "escalated"
    """The agent withheld its actions and handed the document to a person."""
    FAILED = "failed"
    """The run stopped before a decision: unreadable input, extraction failure."""
    BUDGET_EXCEEDED = "budget_exceeded"
    """The hard token budget stopped the run (README section 8, cost ceiling)."""


class StepTrace(BaseModel):
    """One node of the graph: what it cost and how long it took."""

    model_config = _FROZEN

    node: str
    model: str | None = None
    prompt: str | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float
    cost_usd: float | None = 0.0
    detail: str | None = None


class ToolCallTrace(BaseModel):
    """One tool call: redacted arguments, outcome and latency."""

    model_config = _FROZEN

    tool: str
    args: dict[str, Any]
    result: str = Field(description='"ok" or "error"')
    latency_ms: float
    summary: str | None = None
    error: str | None = None


class Totals(BaseModel):
    """Run-wide sums."""

    model_config = _FROZEN

    cost_usd: float | None
    latency_ms: float
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int


class RunTrace(BaseModel):
    """Everything that happened in one run, safe to log."""

    model_config = _FROZEN

    run_id: str
    document_id: str | None = Field(description="SHA-256 of the input bytes")
    source_name: str | None
    started_at: datetime
    steps: list[StepTrace]
    tool_calls: list[ToolCallTrace]
    totals: Totals
    outcome: Outcome
    confidence: dict[str, float]
    escalation_reasons: list[str]
    error: str | None = None
    error_category: str | None = None
