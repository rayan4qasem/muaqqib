"""Tool 3: draft a reply in formal administrative Arabic.

Drafts are filled from versioned templates rather than written by a model. An
official reply must not promise anything the document did not ask for, and a
template cannot. Anything the agent does not know (the signatory, a missing sender)
is left as a visible ``[...]`` placeholder and listed, never guessed. The result is
always a draft: nothing is sent.
"""

from __future__ import annotations

import re
from string import Template as StringTemplate
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from muaqqib.arabic.dates import HijriRangeError, to_hijri
from muaqqib.arabic.normalize import to_arabic_indic_digits
from muaqqib.schemas.decision import ReplyKind
from muaqqib.schemas.document import ExtractedDocument
from muaqqib.tools import ToolError
from muaqqib.tools.templates import load_template

_PLACEHOLDER: Final = re.compile(r"\[[^\]\n]+\]")


class DraftReplyArgs(BaseModel):
    """Arguments of :func:`draft_reply`."""

    model_config = ConfigDict(frozen=True)

    document: ExtractedDocument
    kind: ReplyKind = ReplyKind.ACKNOWLEDGEMENT
    signatory: str | None = Field(default=None, description="Name and title of the signer")


class ReplyDraft(BaseModel):
    """A reply ready for a person to review, edit and sign."""

    model_config = ConfigDict(frozen=True)

    kind: ReplyKind
    subject: str
    body: str
    placeholders: list[str]
    template: str
    status: Literal["draft"] = "draft"
    document_id: str
    in_reply_to: str | None


def _hijri_text(doc: ExtractedDocument) -> str | None:
    if doc.issue_date is None:
        return None
    if doc.issue_date.hijri:
        return to_arabic_indic_digits(doc.issue_date.hijri) + "هـ"
    try:
        return to_arabic_indic_digits(str(to_hijri(doc.issue_date.earliest))) + "هـ"
    except HijriRangeError:
        return None


def _opening(doc: ExtractedDocument) -> str:
    parts = ["إشارة إلى خطابكم"]
    if doc.reference_number:
        parts.append(f"رقم {doc.reference_number}")
    issued = _hijri_text(doc)
    if issued:
        parts.append(f"وتاريخ {issued}")
    if doc.subject:
        parts.append(f"بشأن {doc.subject}")
    return " ".join(parts) + "،"


def _deadline_clause(doc: ExtractedDocument, kind: ReplyKind) -> str:
    dated = [d.act_by for d in doc.deadlines if d.act_by is not None]
    if not dated:
        return ""
    first = min(dated)
    try:
        due = to_arabic_indic_digits(str(to_hijri(first))) + "هـ"
    except HijriRangeError:
        due = to_arabic_indic_digits(first.isoformat()) + "م"
    if kind is ReplyKind.SUBMISSION:
        return f"، وذلك ضمن المهلة المحددة التي تنتهي في {due}"
    return f"، وسيتم تزويدكم بالمطلوب قبل انتهاء المهلة المحددة في {due}"


def _document_list(items: list[str]) -> str:
    return "\n".join(
        f"{to_arabic_indic_digits(str(number))}- {item}" for number, item in enumerate(items, 1)
    )


def draft_reply(args: DraftReplyArgs) -> ReplyDraft:
    """Fill the reply template that fits ``args.kind``.

    Raises:
        ToolError: For a submission letter when the document lists no documents.
    """
    doc = args.document
    if args.kind is ReplyKind.SUBMISSION and not doc.required_documents:
        msg = "a submission letter needs the list of requested documents; none was extracted"
        raise ToolError(msg)
    template = load_template(f"reply_{args.kind}")
    if doc.reference_number:
        subject = f"الرد على خطابكم رقم {doc.reference_number}"
    elif doc.subject:
        subject = f"بشأن {doc.subject}"
    else:
        subject = "[موضوع الخطاب]"
    body = StringTemplate(template.text).substitute(
        subject_line=subject,
        addressee=doc.issuing_body or "[الجهة المرسلة]",
        opening=_opening(doc),
        deadline_clause=_deadline_clause(doc, args.kind),
        document_list=_document_list(doc.required_documents),
        signatory=args.signatory or doc.recipient or "[الاسم والصفة]",
    )
    return ReplyDraft(
        kind=args.kind,
        subject=subject,
        body=body,
        placeholders=sorted(set(_PLACEHOLDER.findall(body))),
        template=template.ref,
        document_id=doc.source.sha256,
        in_reply_to=doc.reference_number,
    )
