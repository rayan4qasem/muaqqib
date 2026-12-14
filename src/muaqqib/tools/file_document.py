"""Tool 1: decide where a document is filed and how it is tagged.

Read-only: it computes a filing record and touches nothing. Storing the record is
the registry's job, so the tool can be tested as a plain function.
"""

from __future__ import annotations

import re
from typing import Final

from pydantic import BaseModel, ConfigDict

from muaqqib.arabic.normalize import normalize_for_matching, to_western_digits
from muaqqib.schemas.document import ExtractedDocument

_TOPICS: Final = (
    ("missing_documents", ("استكمال", "نقص", "المستندات التالية", "تزويدنا")),
    ("renewal", ("تجديد",)),
    ("violation", ("مخالفة", "مخالفات", "إنذار")),
    ("payment", ("سداد", "رسوم", "غرامة", "فاتورة", "مستحقات")),
    ("meeting", ("اجتماع", "دعوة", "حضور")),
    ("employee", ("موظف", "الموظف", "الموارد البشرية", "إجازة")),
    ("approval", ("موافقة", "اعتماد")),
)
_UNSAFE: Final = re.compile(r"[^\w\-]+")


class FileDocumentArgs(BaseModel):
    """Arguments of :func:`file_document`."""

    model_config = ConfigDict(frozen=True)

    document: ExtractedDocument


class FilingRecord(BaseModel):
    """Where the document goes and how to find it again."""

    model_config = ConfigDict(frozen=True)

    category: str
    """``<document_type>/<topic>``, e.g. ``official_request/missing_documents``."""
    folder: str
    """``<hijri year>/<issuing body>/<category>``."""
    file_name: str
    tags: list[str]
    document_id: str
    reference_number: str | None


def topic_of(document: ExtractedDocument) -> str:
    """The first topic whose cue appears in the subject or the requested actions."""
    haystack = normalize_for_matching(
        " ".join([document.subject or "", *document.required_actions])
    )
    for topic, cues in _TOPICS:
        if any(normalize_for_matching(cue) in haystack for cue in cues):
            return topic
    return "general"


def _slug(text: str) -> str:
    return _UNSAFE.sub("-", to_western_digits(text)).strip("-") or "x"


def file_document(args: FileDocumentArgs) -> FilingRecord:
    """Compute the filing record for a validated document."""
    doc = args.document
    topic = topic_of(doc)
    category = f"{doc.document_type}/{topic}"
    issue = doc.issue_date
    year = (
        issue.hijri.split("/")[0]
        if issue and issue.hijri
        else (str(issue.earliest.year) + "م" if issue else "undated")
    )
    sender = doc.issuing_body or "unknown_sender"
    stamp = (
        issue.hijri.replace("/", "-")
        if issue and issue.hijri
        else (issue.earliest.isoformat() if issue else "undated")
    )
    reference = _slug(doc.reference_number) if doc.reference_number else doc.source.sha256[:8]
    tags = [str(doc.document_type), topic]
    if doc.deadlines:
        tags.append("has_deadline")
    if doc.needs_review:
        tags.append("needs_review")
    if doc.injection_suspected:
        tags.append("injection_suspected")
    return FilingRecord(
        category=category,
        folder=f"{year}/{sender}/{category}",
        file_name=f"{stamp}_{reference}",
        tags=tags,
        document_id=doc.source.sha256,
        reference_number=doc.reference_number,
    )
