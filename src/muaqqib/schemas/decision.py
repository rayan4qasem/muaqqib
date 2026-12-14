"""What the agent decided a document requires, and which tools it will run.

The decision is made by explicit, readable rules over a validated
:class:`~muaqqib.schemas.document.ExtractedDocument` (README section 3, "the agent
loop is yours"), so every action can be traced back to a field and a reason.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

_FROZEN = ConfigDict(frozen=True)


class Requirement(StrEnum):
    """The main thing a document asks of its recipient."""

    SUBMIT_DOCUMENTS = "submit_documents"
    """Send specific documents (استكمال المستندات)."""
    TAKE_ACTION = "take_action"
    """Do something other than sending documents: pay, fill a form, attend, update."""
    REPLY = "reply"
    """Answer a letter that expects an answer but asks for nothing specific."""
    INFORMATIONAL = "informational"
    """Read and file; nothing is owed."""


class ToolName(StrEnum):
    """The five tools of the act step (README section 3)."""

    FILE_DOCUMENT = "file_document"
    CREATE_DEADLINE = "create_deadline"
    BUILD_CHECKLIST = "build_checklist"
    DRAFT_REPLY = "draft_reply"
    ESCALATE = "escalate"


class ReplyKind(StrEnum):
    """Which reply template fits the document."""

    ACKNOWLEDGEMENT = "acknowledgement"
    """Confirms receipt and says the matter is being handled."""
    SUBMISSION = "submission"
    """A cover letter for the documents the sender asked for."""


class PlannedAction(BaseModel):
    """One tool call the decision asks the act step to make."""

    model_config = _FROZEN

    tool: ToolName
    reason: str
    deadline_index: int | None = Field(
        default=None, description="Which deadline of the document, for create_deadline"
    )
    needs_confirmation: bool = Field(
        default=False, description="Create as a draft a person must confirm"
    )
    reply_kind: ReplyKind | None = None


class BlockedAction(BaseModel):
    """An action the rules withheld, and why. Shown so a person can do it by hand."""

    model_config = _FROZEN

    tool: ToolName
    reason: str


class AgentDecision(BaseModel):
    """The output of the decide step."""

    model_config = _FROZEN

    requirement: Requirement
    needs_reply: bool
    has_deadline: bool
    escalate: bool
    escalation_reasons: list[str]
    actions: list[PlannedAction]
    blocked: list[BlockedAction]
    confidence: float = Field(description="Lowest confidence among the fields the decision used")
    rationale: list[str] = Field(description="Each rule that fired, in order, in plain words")

    def planned(self, tool: ToolName) -> list[PlannedAction]:
        """The planned calls of one tool, in order."""
        return [action for action in self.actions if action.tool is tool]
