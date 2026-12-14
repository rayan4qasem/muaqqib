"""The state that flows through the graph, and the report a run ends with."""

from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, TypedDict

from pydantic import BaseModel, ConfigDict

from muaqqib.extraction.base import ExtractorOutput
from muaqqib.ingest.loader import LoadedDocument
from muaqqib.ingest.ocr import OcrResult
from muaqqib.schemas.decision import AgentDecision
from muaqqib.schemas.document import ExtractedDocument
from muaqqib.schemas.trace import Outcome, RunTrace, StepTrace, ToolCallTrace
from muaqqib.tools.build_checklist import Checklist
from muaqqib.tools.create_deadline import DeadlineEntry
from muaqqib.tools.draft_reply import ReplyDraft
from muaqqib.tools.escalate import Escalation
from muaqqib.tools.file_document import FilingRecord
from muaqqib.tools.registry import ToolOutcome


class AgentReport(BaseModel):
    """What a run produced: the document, the decision, every tool result, the trace."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    outcome: Outcome
    summary: list[str]
    document: ExtractedDocument | None
    decision: AgentDecision | None
    filing: FilingRecord | None = None
    deadlines: list[DeadlineEntry] = []
    checklist: Checklist | None = None
    reply: ReplyDraft | None = None
    escalation: Escalation | None = None
    tool_errors: list[str] = []
    trace: RunTrace


class AgentState(TypedDict, total=False):
    """Graph state. Nodes return partial updates; traces accumulate via ``operator.add``."""

    run_id: str
    started_at: datetime
    source: LoadedDocument
    text: str
    ocr: OcrResult | None
    extraction: ExtractorOutput
    document: ExtractedDocument
    decision: AgentDecision
    outcomes: list[ToolOutcome]
    error: str
    error_category: str
    steps: Annotated[list[StepTrace], operator.add]
    tool_calls: Annotated[list[ToolCallTrace], operator.add]
    report: AgentReport
