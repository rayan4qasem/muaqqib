"""Optional Langfuse export of every run (README section 9): one decorator per node.

Off unless ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY`` are set, and then it
needs the ``langfuse`` extra (``uv sync --extra langfuse``). A run becomes one
Langfuse trace: a root ``muaqqib.run`` observation, a span per graph node with its
real timing, a generation under each node that called a model (model, tokens,
cost, prompt version) and a tool observation per tool call.

Spans are exported in the background and flushed when the process exits, so a run
never waits on the Langfuse server.

Nothing unredacted leaves the process. The decorator never sends a node's input or
output state, which holds the letter itself; it sends only the node's
:class:`~muaqqib.schemas.trace.StepTrace` and
:class:`~muaqqib.schemas.trace.ToolCallTrace` records, which pass through PII
redaction when they are built, and the client masks every payload with
:func:`~muaqqib.guardrails.pii.redact_data` once more before export.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

from muaqqib.guardrails.pii import redact, redact_data
from muaqqib.schemas.trace import RunTrace, StepTrace, ToolCallTrace

if TYPE_CHECKING:
    from langfuse import Langfuse
    from langfuse._client.span import LangfuseObservationWrapper

    from muaqqib.agent.state import AgentReport, AgentState
    from muaqqib.config import Settings


class Node(Protocol):
    """A graph node, as LangGraph calls it."""

    def __call__(self, state: AgentState) -> AgentState:
        """Read the state and return a partial update."""
        ...


ROOT_NAME: Final = "muaqqib.run"


class LangfuseNotInstalledError(RuntimeError):
    """Langfuse keys are configured but the ``langfuse`` extra is not installed."""


def _mask(*, data: Any, **_: Any) -> Any:
    return redact_data(data)


def _step_metadata(step: StepTrace) -> dict[str, Any]:
    return {
        "latency_ms": step.latency_ms,
        "llm_calls": step.llm_calls,
        "prompt": step.prompt,
        "detail": step.detail,
    }


def run_output(trace: RunTrace) -> dict[str, Any]:
    """What the root observation reports: the outcome and totals, all redacted."""
    return {
        "outcome": str(trace.outcome),
        "totals": trace.totals.model_dump(mode="json"),
        "confidence": trace.confidence,
        "escalation_reasons": trace.escalation_reasons,
        "error": trace.error,
        "error_category": trace.error_category,
    }


class LangfuseTracer:
    """Sends the agent's runs to a Langfuse client."""

    def __init__(self, client: Langfuse) -> None:
        """Wrap ``client``; tests pass one with an in-memory span exporter."""
        self.client = client

    @contextmanager
    def run(self, run_id: str, source_name: str | None) -> Iterator[Callable[[AgentReport], None]]:
        """Open the root observation; yields a function to record the finished report."""
        with self.client.start_as_current_observation(
            name=ROOT_NAME,
            as_type="agent",
            metadata={"run_id": run_id, "source_name": redact(source_name or "")},
        ) as root:

            def finish(report: AgentReport) -> None:
                trace = report.trace
                root.update(
                    output=run_output(trace),
                    metadata={"run_id": run_id, "document_id": trace.document_id},
                    level="ERROR" if trace.error else None,
                    status_message=trace.error,
                )

            yield finish

    def node(self, name: str, node: Node) -> Node:
        """Wrap a graph node so each call is a span carrying its step and tool records."""

        @functools.wraps(node)
        def traced(state: AgentState) -> AgentState:
            with self.client.start_as_current_observation(name=name, as_type="span") as span:
                update = node(state)
                self._record(span, update)
            return update

        return traced

    def _record(self, span: LangfuseObservationWrapper, update: Mapping[str, Any]) -> None:
        error = update.get("error")
        for step in cast("list[StepTrace]", update.get("steps", [])):
            span.update(
                metadata=_step_metadata(step),
                level="ERROR" if error else None,
                status_message=redact(error) if error else None,
            )
            if step.model is not None:
                span.start_observation(
                    name=f"{step.node}.llm",
                    as_type="generation",
                    model=step.model,
                    usage_details={"input": step.input_tokens, "output": step.output_tokens},
                    cost_details=None if step.cost_usd is None else {"total": step.cost_usd},
                    metadata=_step_metadata(step),
                ).end()
        for call in cast("list[ToolCallTrace]", update.get("tool_calls", [])):
            span.start_observation(
                name=call.tool,
                as_type="tool",
                input=call.args,
                output=call.summary,
                level="ERROR" if call.result == "error" else None,
                status_message=call.error,
                metadata={"latency_ms": call.latency_ms},
            ).end()


@functools.cache
def _client(public_key: str, secret_key: str, host: str | None) -> Langfuse:
    try:
        from langfuse import Langfuse  # noqa: PLC0415 - optional dependency
    except ImportError as exc:  # pragma: no cover - the dev environment has the extra
        msg = "LANGFUSE_* keys are set but langfuse is not installed: uv sync --extra langfuse"
        raise LangfuseNotInstalledError(msg) from exc
    return Langfuse(public_key=public_key, secret_key=secret_key, base_url=host, mask=_mask)


def make_tracer(settings: Settings) -> LangfuseTracer | None:
    """A tracer when both Langfuse keys are configured, else None (tracing off).

    Raises:
        LangfuseNotInstalledError: If keys are set but the extra is missing.
    """
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None
    return LangfuseTracer(
        _client(
            settings.langfuse_public_key,
            settings.langfuse_secret_key.get_secret_value(),
            settings.langfuse_host,
        )
    )
