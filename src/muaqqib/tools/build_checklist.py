"""Tool 4: turn requested documents and actions into a checklist.

Items are de-duplicated with Arabic normalization, so ``صورة الهوية`` and
``صورة الهويّة`` become one item, and every item carries the earliest safe due date
of the document's deadlines.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict

from muaqqib.arabic.normalize import normalize_for_matching
from muaqqib.schemas.document import ExtractedDocument
from muaqqib.tools import ToolError


class ItemKind(StrEnum):
    """What a checklist item asks for."""

    DOCUMENT = "document"
    ACTION = "action"


class BuildChecklistArgs(BaseModel):
    """Arguments of :func:`build_checklist`."""

    model_config = ConfigDict(frozen=True)

    document: ExtractedDocument
    include_actions: bool = True


class ChecklistItem(BaseModel):
    """One thing to provide or do."""

    model_config = ConfigDict(frozen=True)

    text: str
    kind: ItemKind
    done: bool = False


class Checklist(BaseModel):
    """Everything the document asks for, with the date it is due."""

    model_config = ConfigDict(frozen=True)

    title: str
    items: list[ChecklistItem]
    due: date | None
    due_is_exact: bool
    document_id: str
    reference_number: str | None

    def to_markdown(self) -> str:
        """Render as a Markdown task list."""
        lines = [f"### {self.title}"]
        if self.due is not None:
            note = "" if self.due_is_exact else " (approximate)"
            lines.append(f"Due by {self.due.isoformat()}{note}")
        lines.extend(f"- [{'x' if item.done else ' '}] {item.text}" for item in self.items)
        return "\n".join(lines)


_DOCUMENT_CUES: Final = tuple(
    normalize_for_matching(cue) for cue in ("المستندات", "الوثائق", "المرفقات", "المتطلبات")
)


def _covers_documents(action: str) -> bool:
    text = normalize_for_matching(action)
    return any(cue in text for cue in _DOCUMENT_CUES)


def build_checklist(args: BuildChecklistArgs) -> Checklist:
    """Build the checklist for a validated document.

    Raises:
        ToolError: If the document asks for nothing.
    """
    doc = args.document
    candidates = [(text, ItemKind.DOCUMENT) for text in doc.required_documents]
    if args.include_actions:
        candidates.extend(
            (text, ItemKind.ACTION)
            for text in doc.required_actions
            # "send the documents below" adds nothing once the documents are listed
            if not (doc.required_documents and _covers_documents(text))
        )
    seen: set[str] = set()
    items: list[ChecklistItem] = []
    for text, kind in candidates:
        key = normalize_for_matching(text).strip(" .،:")
        if key and key not in seen:
            seen.add(key)
            items.append(ChecklistItem(text=text.strip(), kind=kind))
    if not items:
        msg = "the document lists no documents or actions to put on a checklist"
        raise ToolError(msg)
    dated = [d for d in doc.deadlines if d.act_by is not None]
    first = min(dated, key=lambda d: d.act_by or date.max) if dated else None
    return Checklist(
        title=f"المطلوب: {doc.subject or doc.reference_number or doc.source.name}",
        items=items,
        due=first.act_by if first else None,
        due_is_exact=first.is_exact if first else False,
        document_id=doc.source.sha256,
        reference_number=doc.reference_number,
    )
