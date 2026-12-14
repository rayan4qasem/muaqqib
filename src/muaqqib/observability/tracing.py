"""Build the run trace of README section 9 from what each graph node reports.

Every node returns one :class:`~muaqqib.schemas.trace.StepTrace`; the act node
also returns one :class:`~muaqqib.schemas.trace.ToolCallTrace` per tool call. This
module turns those into a :class:`~muaqqib.schemas.trace.RunTrace` with totals.
Everything that goes into a trace passes through PII redaction first.

The same records are what :mod:`muaqqib.observability.langfuse` exports, one
decorator per node, when Langfuse is configured.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from muaqqib.guardrails.pii import redact, redact_data
from muaqqib.llm import Usage
from muaqqib.observability.cost import cost_usd
from muaqqib.schemas.trace import Outcome, RunTrace, StepTrace, ToolCallTrace, Totals


def llm_step(  # noqa: PLR0913 - one keyword per trace column
    node: str,
    *,
    model: str | None,
    usage: Usage,
    latency_ms: float,
    calls: int,
    prompt: str | None = None,
    detail: str | None = None,
) -> StepTrace:
    """A step that may have called a model; cost is computed from the usage."""
    return StepTrace(
        node=node,
        model=model,
        prompt=prompt,
        llm_calls=calls,
        input_tokens=usage.input_tokens
        + usage.cache_read_input_tokens
        + usage.cache_creation_input_tokens,
        output_tokens=usage.output_tokens,
        latency_ms=round(latency_ms, 3),
        cost_usd=cost_usd(model, usage),
        detail=redact(detail) if detail else None,
    )


def local_step(node: str, latency_ms: float, detail: str | None = None) -> StepTrace:
    """A step that ran only local code."""
    return StepTrace(
        node=node, latency_ms=round(latency_ms, 3), detail=redact(detail) if detail else None
    )


def tool_trace(  # noqa: PLR0913
    tool: str,
    args: Mapping[str, Any],
    *,
    ok: bool,
    latency_ms: float,
    summary: str | None = None,
    error: str | None = None,
) -> ToolCallTrace:
    """One tool call, with its arguments redacted."""
    return ToolCallTrace(
        tool=tool,
        args=redact_data(dict(args)),
        result="ok" if ok else "error",
        latency_ms=round(latency_ms, 3),
        summary=redact(summary) if summary else None,
        error=redact(error) if error else None,
    )


def totals(steps: Sequence[StepTrace], tool_calls: Sequence[ToolCallTrace]) -> Totals:
    """Sum a run's steps. Cost is None if any step's model had no known price."""
    costs = [step.cost_usd for step in steps]
    return Totals(
        cost_usd=None if any(c is None for c in costs) else round(sum(c or 0.0 for c in costs), 6),
        latency_ms=round(sum(s.latency_ms for s in steps), 3),
        llm_calls=sum(s.llm_calls for s in steps),
        tool_calls=len(tool_calls),
        input_tokens=sum(s.input_tokens for s in steps),
        output_tokens=sum(s.output_tokens for s in steps),
    )


def build_trace(  # noqa: PLR0913
    *,
    run_id: str,
    document_id: str | None,
    source_name: str | None,
    started_at: datetime,
    steps: Sequence[StepTrace],
    tool_calls: Sequence[ToolCallTrace],
    outcome: Outcome,
    confidence: Mapping[str, float],
    escalation_reasons: Sequence[str],
    error: str | None = None,
    error_category: str | None = None,
) -> RunTrace:
    """Assemble the complete, redacted trace of one run."""
    return RunTrace(
        run_id=run_id,
        document_id=document_id,
        source_name=redact(source_name) if source_name else None,
        started_at=started_at,
        steps=list(steps),
        tool_calls=list(tool_calls),
        totals=totals(steps, tool_calls),
        outcome=outcome,
        confidence=dict(confidence),
        escalation_reasons=[redact(r) for r in escalation_reasons],
        error=redact(error) if error else None,
        error_category=error_category,
    )
