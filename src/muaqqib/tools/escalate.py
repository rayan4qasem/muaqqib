"""Tool 5: hand a document to a person, with the reasons and nothing sensitive.

The escalation summary is what a reviewer reads first, so it says what the agent
found and why it stopped, in a fixed shape. Identity numbers are masked
(:mod:`muaqqib.guardrails.pii`), because escalations are routed and logged.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from muaqqib.arabic.identifiers import Failure
from muaqqib.guardrails.pii import redact
from muaqqib.schemas.document import ExtractedDocument
from muaqqib.tools import ToolError

# For reasons passed in by hand (MCP, API); the agent's own cases are read off the document.
_URGENT_CUES: Final = (
    "instructions aimed at an AI",
    "bad_checksum",
    "could not be dated",
    "truncated",
)


class Priority(StrEnum):
    """How soon a person should look."""

    HIGH = "high"
    NORMAL = "normal"


class EscalateArgs(BaseModel):
    """Arguments of :func:`escalate`."""

    model_config = ConfigDict(frozen=True)

    document: ExtractedDocument
    reasons: list[str] = Field(min_length=1)
    withheld: list[str] = Field(default_factory=list, description="Actions the agent did not take")


class Escalation(BaseModel):
    """A request for human review."""

    model_config = ConfigDict(frozen=True)

    priority: Priority
    reasons: list[str]
    withheld: list[str]
    summary: str
    document_id: str
    reference_number: str | None
    status: str = "open"


def _priority(doc: ExtractedDocument, reasons: list[str]) -> Priority:
    urgent = (
        doc.injection_suspected
        or any(i.failure is Failure.BAD_CHECKSUM for i in doc.identifiers)
        or any(d.act_by is None for d in doc.deadlines)
        or any(i.code == "truncated" for i in doc.issues)  # the cut may hold a deadline
    )
    if urgent or any(c in r for r in reasons for c in _URGENT_CUES):
        return Priority.HIGH
    return Priority.NORMAL


def escalate(args: EscalateArgs) -> Escalation:
    """Open an escalation for a validated document.

    Raises:
        ToolError: If every reason is blank.
    """
    reasons = [redact(r.strip()) for r in args.reasons if r.strip()]
    if not reasons:
        msg = "an escalation needs at least one non-empty reason"
        raise ToolError(msg)
    doc = args.document
    lines = [
        f"Document: {doc.source.name} ({doc.document_type})",
        f"From: {doc.issuing_body or 'unknown sender'}",
        f"Reference: {doc.reference_number or 'none found'}",
        f"Subject: {doc.subject or 'none found'}",
        "Why a person is needed:",
        *(f"- {reason}" for reason in reasons),
    ]
    if args.withheld:
        lines.append("Not done by the agent:")
        lines.extend(f"- {item}" for item in args.withheld)
    return Escalation(
        priority=_priority(doc, reasons),
        reasons=reasons,
        withheld=[redact(item) for item in args.withheld],
        summary=redact("\n".join(lines)),
        document_id=doc.source.sha256,
        reference_number=doc.reference_number,
    )
