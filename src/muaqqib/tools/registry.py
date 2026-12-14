"""One place that knows every tool: its schema, its function, and how to call it safely.

The agent's act step and the MCP server both go through :func:`call_tool`, so
arguments are always validated by the tool's Pydantic model before the function
runs (README section 8: no unvalidated data reaches a tool), and every call is timed
and reported the same way.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from pydantic import BaseModel, ValidationError

from muaqqib.schemas.decision import ToolName
from muaqqib.tools import ToolError
from muaqqib.tools.build_checklist import BuildChecklistArgs, Checklist, build_checklist
from muaqqib.tools.create_deadline import CreateDeadlineArgs, DeadlineEntry, create_deadline
from muaqqib.tools.draft_reply import DraftReplyArgs, ReplyDraft, draft_reply
from muaqqib.tools.escalate import EscalateArgs, Escalation, escalate
from muaqqib.tools.file_document import FileDocumentArgs, FilingRecord, file_document


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool's name, description, argument and result models, and function."""

    name: ToolName
    description: str
    args_model: type[BaseModel]
    result_model: type[BaseModel]
    function: Callable[[Any], BaseModel]
    summarize: Callable[[Any], str]


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    """The result of one call, successful or not."""

    tool: ToolName
    result: BaseModel | None
    error: str | None
    latency_ms: float
    summary: str | None = None

    @property
    def ok(self) -> bool:
        """True when the tool returned a result."""
        return self.error is None


def _filing(r: FilingRecord) -> str:
    return f"filed under {r.folder}"


def _deadline(r: DeadlineEntry) -> str:
    when = r.act_by.isoformat() if r.is_exact else f"{r.act_by} to {r.latest}"
    return f"deadline {when} ({r.status})"


def _checklist(r: Checklist) -> str:
    return f"{len(r.items)} checklist item(s)"


def _draft(r: ReplyDraft) -> str:
    return f"{r.kind} reply drafted, {len(r.placeholders)} placeholder(s) to fill"


def _escalation(r: Escalation) -> str:
    return f"escalated ({r.priority}): {len(r.reasons)} reason(s)"


REGISTRY: Final[dict[ToolName, ToolSpec]] = {
    spec.name: spec
    for spec in (
        ToolSpec(
            ToolName.FILE_DOCUMENT,
            "Decide the folder, category and tags a document is filed under.",
            FileDocumentArgs,
            FilingRecord,
            file_document,
            _filing,
        ),
        ToolSpec(
            ToolName.CREATE_DEADLINE,
            "Create a calendar entry for one of the document's computed deadlines.",
            CreateDeadlineArgs,
            DeadlineEntry,
            create_deadline,
            _deadline,
        ),
        ToolSpec(
            ToolName.BUILD_CHECKLIST,
            "List the documents and actions the letter asks for, with the due date.",
            BuildChecklistArgs,
            Checklist,
            build_checklist,
            _checklist,
        ),
        ToolSpec(
            ToolName.DRAFT_REPLY,
            "Draft a formal Arabic reply from a versioned template. Never sends it.",
            DraftReplyArgs,
            ReplyDraft,
            draft_reply,
            _draft,
        ),
        ToolSpec(
            ToolName.ESCALATE,
            "Hand the document to a person with the reasons; identity numbers masked.",
            EscalateArgs,
            Escalation,
            escalate,
            _escalation,
        ),
    )
}


def call_tool(name: ToolName, args: BaseModel | Mapping[str, Any]) -> ToolOutcome:
    """Validate ``args`` against the tool's model, run it, and time it.

    Never raises for a bad call: invalid arguments and :class:`ToolError` come back
    as an outcome with ``error`` set, so the agent can report and escalate.
    """
    spec = REGISTRY[name]
    started = time.perf_counter()
    try:
        validated = (
            args
            if isinstance(args, spec.args_model)
            else spec.args_model.model_validate(
                args.model_dump() if isinstance(args, BaseModel) else args
            )
        )
        result = spec.function(validated)
    except ValidationError as exc:
        error = f"invalid arguments: {exc.error_count()} error(s): " + "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:3]
        )
        return ToolOutcome(name, None, error, (time.perf_counter() - started) * 1000)
    except ToolError as exc:
        return ToolOutcome(name, None, str(exc), (time.perf_counter() - started) * 1000)
    latency_ms = (time.perf_counter() - started) * 1000
    return ToolOutcome(name, result, None, latency_ms, spec.summarize(result))
