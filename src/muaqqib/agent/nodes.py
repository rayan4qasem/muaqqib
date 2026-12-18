"""The five graph nodes: ingest → extract → decide → act → report.

Each node is a method that reads the state and returns a partial update plus one
trace step. Failures never raise out of a node: they set ``error`` and
``error_category`` and the graph routes straight to ``report``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from muaqqib.agent.decision import decide
from muaqqib.agent.state import AgentReport, AgentState
from muaqqib.extraction.base import ExtractionError, Extractor
from muaqqib.guardrails.confidence import ConfidenceGate, overall
from muaqqib.guardrails.validators import validate_payload
from muaqqib.ingest.ocr import OcrEngine, OcrError, read_text
from muaqqib.llm import BudgetExceededError, LLMError
from muaqqib.observability.langfuse import LangfuseTracer
from muaqqib.observability.tracing import build_trace, llm_step, local_step, tool_trace
from muaqqib.schemas.decision import AgentDecision, PlannedAction, ReplyKind, ToolName
from muaqqib.schemas.document import ExtractedDocument, SourceInfo
from muaqqib.schemas.trace import Outcome
from muaqqib.tools.build_checklist import BuildChecklistArgs, Checklist
from muaqqib.tools.create_deadline import CreateDeadlineArgs, DeadlineEntry
from muaqqib.tools.draft_reply import DraftReplyArgs, ReplyDraft
from muaqqib.tools.escalate import EscalateArgs, Escalation
from muaqqib.tools.file_document import FileDocumentArgs, FilingRecord
from muaqqib.tools.registry import ToolOutcome, call_tool


@dataclass(frozen=True, slots=True)
class AgentDeps:
    """What the nodes need from outside: the engines and the thresholds."""

    extractor: Extractor
    ocr: OcrEngine | None = None
    gate: ConfidenceGate = field(default_factory=ConfidenceGate)
    signatory: str | None = None
    """Name and title to sign drafted replies with; a placeholder if None."""
    tracer: LangfuseTracer | None = None
    """Exports each run to Langfuse when configured; None means tracing is off."""


def _budget_hit(exc: BaseException) -> bool:
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, BudgetExceededError):
            return True
        cause = cause.__cause__
    return False


def _failure(node: str, exc: BaseException, category: str, started: float) -> AgentState:
    return {
        "error": f"{node}: {exc}",
        "error_category": "budget" if _budget_hit(exc) else category,
        "steps": [local_step(node, (time.perf_counter() - started) * 1000, f"failed: {exc}")],
    }


def _args_for(
    action: PlannedAction, doc: ExtractedDocument, deps: AgentDeps
) -> tuple[BaseModel, dict[str, Any]]:
    """The validated arguments for a planned call, and their loggable summary."""
    summary: dict[str, Any] = {"document_id": doc.source.sha256[:16]}
    args: BaseModel
    match action.tool:
        case ToolName.FILE_DOCUMENT:
            args = FileDocumentArgs(document=doc)
        case ToolName.CREATE_DEADLINE:
            index = action.deadline_index or 0
            args = CreateDeadlineArgs(
                document=doc, deadline_index=index, needs_confirmation=action.needs_confirmation
            )
            summary |= {"deadline_index": index, "needs_confirmation": action.needs_confirmation}
        case ToolName.BUILD_CHECKLIST:
            args = BuildChecklistArgs(document=doc)
        case ToolName.DRAFT_REPLY:
            kind = action.reply_kind or ReplyKind.ACKNOWLEDGEMENT
            args = DraftReplyArgs(document=doc, kind=kind, signatory=deps.signatory)
            summary |= {"kind": str(kind)}
        case ToolName.ESCALATE:  # pragma: no cover - escalate is called by act() directly
            msg = "escalate is not planned through _args_for"
            raise ValueError(msg)
    return args, summary


class AgentNodes:
    """The graph's node functions, bound to their dependencies."""

    def __init__(self, deps: AgentDeps) -> None:
        """Bind the nodes to ``deps``."""
        self.deps = deps

    def ingest(self, state: AgentState) -> AgentState:
        """Get the document's text, running OCR when the source is a scan or PDF."""
        started = time.perf_counter()
        source = state["source"]
        try:
            text = read_text(source, self.deps.ocr)
        except (OcrError, LLMError, OSError) as exc:
            return _failure("ingest", exc, "ocr", started)
        latency = (time.perf_counter() - started) * 1000
        if text.ocr is None:
            step = local_step("ingest", latency, f"{source.kind} input, no OCR needed")
        else:
            step = llm_step(
                "ingest",
                model=text.ocr.model,
                usage=text.ocr.usage,
                latency_ms=latency,
                calls=1 if text.ocr.model else 0,
                prompt=text.ocr.prompt,
                detail=f"OCR with {text.ocr.engine}",
            )
        return {"text": text.text, "ocr": text.ocr, "steps": [step]}

    def extract(self, state: AgentState) -> AgentState:
        """Extract fields and validate them against checksums, calendars and the text."""
        started = time.perf_counter()
        source, text, ocr = state["source"], state["text"], state.get("ocr")
        try:
            output = self.deps.extractor.extract(text)
        except ExtractionError as exc:
            return _failure("extract", exc, exc.category, started)
        document = validate_payload(
            output.payload,
            source=SourceInfo(
                name=source.name,
                sha256=source.sha256,
                media_type=source.media_type,
                ocr_engine=ocr.engine if ocr else None,
            ),
            source_text=text,
            extractor=self.deps.extractor.name,
            prompt=output.prompt,
            model=output.model,
            review_threshold=self.deps.gate.threshold,
            ocr_warnings=ocr.warnings if ocr else (),
            ocr_readings=ocr.readings if ocr else (),
        )
        step = llm_step(
            "extract",
            model=output.model,
            usage=output.usage,
            latency_ms=(time.perf_counter() - started) * 1000,
            calls=output.calls,
            prompt=output.prompt,
            detail=f"{self.deps.extractor.name} extractor, {len(document.issues)} issue(s)",
        )
        return {"extraction": output, "document": document, "steps": [step]}

    def decide(self, state: AgentState) -> AgentState:
        """Apply the decision rules."""
        started = time.perf_counter()
        decision = decide(state["document"], self.deps.gate)
        detail = f"{decision.requirement}; " + ", ".join(a.tool for a in decision.actions)
        step = local_step("decide", (time.perf_counter() - started) * 1000, detail)
        return {"decision": decision, "steps": [step]}

    def act(self, state: AgentState) -> AgentState:
        """Run the planned tools in order; escalate last, including any tool failures."""
        started = time.perf_counter()
        doc, decision = state["document"], state["decision"]
        outcomes: list[ToolOutcome] = []
        traces = []
        for action in decision.actions:
            if action.tool is ToolName.ESCALATE:
                continue
            args, summary = _args_for(action, doc, self.deps)
            outcome = call_tool(action.tool, args)
            outcomes.append(outcome)
            traces.append(
                tool_trace(
                    action.tool,
                    summary,
                    ok=outcome.ok,
                    latency_ms=outcome.latency_ms,
                    summary=outcome.summary,
                    error=outcome.error,
                )
            )
        reasons = decision.escalation_reasons + [
            f"{o.tool} failed: {o.error}" for o in outcomes if not o.ok
        ]
        if reasons:
            withheld = [f"{b.tool}: {b.reason}" for b in decision.blocked]
            outcome = call_tool(
                ToolName.ESCALATE, EscalateArgs(document=doc, reasons=reasons, withheld=withheld)
            )
            outcomes.append(outcome)
            traces.append(
                tool_trace(
                    ToolName.ESCALATE,
                    {"document_id": doc.source.sha256[:16], "reasons": len(reasons)},
                    ok=outcome.ok,
                    latency_ms=outcome.latency_ms,
                    summary=outcome.summary,
                    error=outcome.error,
                )
            )
        ok = sum(o.ok for o in outcomes)
        step = local_step(
            "act", (time.perf_counter() - started) * 1000, f"{ok} of {len(outcomes)} tool calls ok"
        )
        return {"outcomes": outcomes, "tool_calls": traces, "steps": [step]}

    def report(self, state: AgentState) -> AgentState:
        """Assemble the report and the trace."""
        started = time.perf_counter()
        doc = state.get("document")
        decision = state.get("decision")
        outcomes = state.get("outcomes", [])
        results = {o.tool: o.result for o in outcomes if o.ok and o.result is not None}
        escalation = results.get(ToolName.ESCALATE)
        outcome = _outcome(state, outcomes, escalation is not None)
        confidence: dict[str, float] = {}
        if doc is not None:
            confidence["extraction"] = overall(doc.confidence)
        if decision is not None:
            confidence["decision"] = decision.confidence
        trace_steps = [
            *state.get("steps", []),
            local_step("report", (time.perf_counter() - started) * 1000, str(outcome)),
        ]
        source = state["source"]
        trace = build_trace(
            run_id=state["run_id"],
            document_id=source.sha256,
            source_name=source.name,
            started_at=state["started_at"],
            steps=trace_steps,
            tool_calls=state.get("tool_calls", []),
            outcome=outcome,
            confidence=confidence,
            escalation_reasons=escalation.reasons if isinstance(escalation, Escalation) else [],
            error=state.get("error"),
            error_category=state.get("error_category"),
        )
        report = AgentReport(
            run_id=state["run_id"],
            outcome=outcome,
            summary=_summary(doc, decision, outcomes, state.get("error")),
            document=doc,
            decision=decision,
            filing=_only(results.get(ToolName.FILE_DOCUMENT), FilingRecord),
            deadlines=[
                o.result
                for o in outcomes
                if o.tool is ToolName.CREATE_DEADLINE and isinstance(o.result, DeadlineEntry)
            ],
            checklist=_only(results.get(ToolName.BUILD_CHECKLIST), Checklist),
            reply=_only(results.get(ToolName.DRAFT_REPLY), ReplyDraft),
            escalation=_only(escalation, Escalation),
            tool_errors=[f"{o.tool}: {o.error}" for o in outcomes if not o.ok],
            trace=trace,
        )
        return {"report": report}


def _only[T: BaseModel](value: BaseModel | None, kind: type[T]) -> T | None:
    return value if isinstance(value, kind) else None


def _outcome(state: AgentState, outcomes: list[ToolOutcome], escalated: bool) -> Outcome:
    if state.get("error"):
        return (
            Outcome.BUDGET_EXCEEDED if state.get("error_category") == "budget" else Outcome.FAILED
        )
    if not escalated:
        return Outcome.COMPLETED
    acted = {
        o.tool
        for o in outcomes
        if o.ok and o.tool not in (ToolName.ESCALATE, ToolName.FILE_DOCUMENT)
    }
    return Outcome.COMPLETED_WITH_ESCALATION if acted else Outcome.ESCALATED


def _summary(
    doc: ExtractedDocument | None,
    decision: AgentDecision | None,
    outcomes: list[ToolOutcome],
    error: str | None,
) -> list[str]:
    lines: list[str] = []
    if error:
        lines.append(f"Stopped: {error}")
    if doc is not None:
        lines.append(
            f"Classified: {doc.document_type}"
            + (f" from {doc.issuing_body}" if doc.issuing_body else "")
            + (f", reference {doc.reference_number}" if doc.reference_number else "")
        )
    if decision is not None:
        lines.append(
            f"Requires: {decision.requirement} (decision confidence {decision.confidence:.2f})"
        )
        lines.extend(f"Withheld {b.tool}: {b.reason}" for b in decision.blocked)
    lines.extend(
        f"{o.tool}: {o.summary}" if o.ok else f"{o.tool} failed: {o.error}" for o in outcomes
    )
    return lines
