"""The decide step: explicit rules from a validated document to a plan of tool calls.

No model is involved. Each rule below reads one or two fields of the validated
document and appends a plain sentence to ``rationale``, so the plan can be explained
line by line (README section 3). The order of the rules is the order of the
explanation.

Guardrails applied here (README section 8):

* A document suspected of prompt injection is filed and escalated, nothing else:
  nothing is drafted or scheduled from text that tried to instruct the agent.
* A field below the confidence threshold may not drive an action on its own. A
  low-confidence deadline is still put on the calendar, but marked for
  confirmation; a low-confidence document type blocks the reply draft.
* Anything validation flagged for review is escalated, with validation's reasons.
"""

from __future__ import annotations

from muaqqib.guardrails.confidence import ConfidenceGate
from muaqqib.schemas.decision import (
    AgentDecision,
    BlockedAction,
    PlannedAction,
    ReplyKind,
    Requirement,
    ToolName,
)
from muaqqib.schemas.document import DocumentType, ExtractedDocument

_ASKS_FOR_RESPONSE = frozenset({DocumentType.OFFICIAL_REQUEST, DocumentType.FORM})


def classify(doc: ExtractedDocument) -> Requirement:
    """What the document mainly requires of its recipient.

    Requested documents decide it before anything else. A notification or circular
    that asks for nothing is informational.
    """
    if doc.required_documents:
        return Requirement.SUBMIT_DOCUMENTS
    if doc.required_actions or doc.document_type in _ASKS_FOR_RESPONSE:
        return Requirement.TAKE_ACTION
    if doc.document_type is DocumentType.CORRESPONDENCE and doc.related_reference:
        return Requirement.REPLY
    return Requirement.INFORMATIONAL


def decide(  # noqa: PLR0912 - one branch per rule, kept flat to read as the rules
    doc: ExtractedDocument, gate: ConfidenceGate | None = None
) -> AgentDecision:
    """Plan the tool calls for ``doc``. Pure: same document, same plan."""
    gate = gate or ConfidenceGate()
    rationale: list[str] = []
    actions = [PlannedAction(tool=ToolName.FILE_DOCUMENT, reason="every document is filed")]
    blocked: list[BlockedAction] = []
    escalation = list(doc.review_reasons)
    used_fields = ["document_type"]

    requirement = classify(doc)
    rationale.append(f"classified as {doc.document_type}; requires: {requirement}")
    needs_reply = requirement in (Requirement.SUBMIT_DOCUMENTS, Requirement.REPLY) or (
        doc.document_type is DocumentType.OFFICIAL_REQUEST
    )
    dated = [i for i, d in enumerate(doc.deadlines) if d.act_by is not None]
    has_deadline = bool(dated)

    if doc.injection_suspected:
        rationale.append(
            "the document contains instructions aimed at an AI system: it is treated as "
            "data only, filed and escalated; no reply, deadline or checklist is produced from it"
        )
        blocked.extend(
            BlockedAction(tool=tool, reason="prompt injection suspected")
            for tool in (ToolName.CREATE_DEADLINE, ToolName.BUILD_CHECKLIST, ToolName.DRAFT_REPLY)
        )
    else:
        # Deadlines: always scheduled when dated; confirmed only when exact and trusted.
        deadline_trusted = gate.allows(doc.confidence, "deadlines")
        if doc.deadlines:
            used_fields.append("deadlines")
        for index, deadline in enumerate(doc.deadlines):
            if deadline.act_by is None:
                rationale.append(f"deadline {deadline.text!r} could not be dated")
                blocked.append(
                    BlockedAction(
                        tool=ToolName.CREATE_DEADLINE,
                        reason=f"{deadline.text!r} has no computable date; a person must set it",
                    )
                )
                continue
            is_exact = deadline.is_exact
            confirm = not deadline_trusted or not is_exact
            actions.append(
                PlannedAction(
                    tool=ToolName.CREATE_DEADLINE,
                    reason=f"deadline {deadline.rule}, act by {deadline.act_by}",
                    deadline_index=index,
                    needs_confirmation=confirm,
                )
            )
            if confirm:
                why = "approximate date" if not is_exact else "low deadline confidence"
                rationale.append(f"deadline {deadline.act_by} needs confirmation ({why})")
            if confirm and is_exact:  # validation already flags approximate dates for review
                escalation.append(f"confirm deadline {deadline.act_by} (low deadline confidence)")

        if doc.required_documents or doc.required_actions:
            count = len(doc.required_documents) + len(doc.required_actions)
            actions.append(
                PlannedAction(
                    tool=ToolName.BUILD_CHECKLIST, reason=f"{count} requested item(s) to track"
                )
            )

        if needs_reply:
            kind = (
                ReplyKind.SUBMISSION
                if requirement is Requirement.SUBMIT_DOCUMENTS
                else ReplyKind.ACKNOWLEDGEMENT
            )
            if gate.allows(doc.confidence, "document_type"):
                actions.append(
                    PlannedAction(
                        tool=ToolName.DRAFT_REPLY,
                        reason=f"{requirement} expects an answer",
                        reply_kind=kind,
                    )
                )
                rationale.append(f"{kind} reply drafted for a person to review and sign")
            else:
                blocked.append(
                    BlockedAction(
                        tool=ToolName.DRAFT_REPLY,
                        reason="unsure what kind of document this is, so unsure how to answer",
                    )
                )
                rationale.append("reply withheld: document type below the confidence threshold")
        elif requirement is Requirement.INFORMATIONAL:
            rationale.append("informational: nothing is owed, so nothing is drafted")

    escalation = list(dict.fromkeys(escalation))  # keep order, drop repeats
    if escalation:
        actions.append(
            PlannedAction(tool=ToolName.ESCALATE, reason=f"{len(escalation)} reason(s) for review")
        )
        rationale.append(f"escalated to a person: {'; '.join(escalation)}")

    _, confidence = gate.weakest(doc.confidence, used_fields)
    return AgentDecision(
        requirement=requirement,
        needs_reply=needs_reply,
        has_deadline=has_deadline,
        escalate=bool(escalation),
        escalation_reasons=escalation,
        actions=actions,
        blocked=blocked,
        confidence=confidence,
        rationale=rationale,
    )
