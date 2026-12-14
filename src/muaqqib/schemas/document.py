"""The document model: what the model proposes, and what validation lets through.

Two layers, matching "the model proposes, Pydantic disposes" (README section 3):

* :class:`ExtractionPayload` is the *model-facing* contract. Its JSON schema is sent
  as the structured-output format, so it only uses constructs that schema supports:
  every field required, nullable where absent, no numeric bounds. Values are
  exactly what the model read, including the verbatim text it read them from.
* :class:`ExtractedDocument` is the *validated* object the rest of the system uses.
  Dates are resolved through the Umm al-Qura calendar with their uncertainty,
  identifiers carry their checksum result, deadlines are computed rather than
  trusted, and every problem found on the way is listed in ``issues``.

Nothing downstream ever sees an :class:`ExtractionPayload` directly.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from muaqqib.arabic.dates import Calendar
from muaqqib.arabic.identifiers import Failure, IdentifierKind


class DocumentType(StrEnum):
    """The broad class of an administrative document."""

    OFFICIAL_REQUEST = "official_request"
    """Asks the recipient to do or submit something."""
    NOTIFICATION = "notification"
    """Informs the recipient of a decision, status or obligation."""
    FORM = "form"
    """A structured form with labelled fields."""
    CORRESPONDENCE = "correspondence"
    """A general letter: reply, thanks, follow-up, introduction."""
    CIRCULAR = "circular"
    """A تعميم addressed to many recipients."""
    OTHER = "other"


class DateRole(StrEnum):
    """What a date in a document refers to."""

    ISSUE = "issue"
    """The document's own date (التاريخ)."""
    REFERENCE = "reference"
    """The date of a letter being replied to (وتاريخ ...)."""
    DEADLINE = "deadline"
    """An explicit due date."""
    OTHER = "other"


class DeadlineBasis(StrEnum):
    """What a relative deadline counts from."""

    ISSUE_DATE = "issue_date"
    RECEIPT = "receipt"
    OTHER = "other"


class Severity(StrEnum):
    """How much a validation issue should reduce trust in the result."""

    INFO = "info"
    WARNING = "warning"
    """Usable, but a person should look."""
    ERROR = "error"
    """A value was rejected or is likely wrong."""


# --- Model-facing payload -----------------------------------------------------

_FORBID = ConfigDict(extra="forbid", frozen=True)


class DateMention(BaseModel):
    """A date as written in the document."""

    model_config = _FORBID

    text: str = Field(description="The date exactly as written, e.g. ١٤٤٧/٠٦/١٥هـ")
    calendar: Calendar
    year: int
    month: int
    day: int
    role: DateRole


class DeadlineMention(BaseModel):
    """A time limit stated in the document."""

    model_config = _FORBID

    text: str = Field(description="The sentence or phrase stating the limit, verbatim")
    days: int | None = Field(description="Length in days for a relative limit, else null")
    due_date: DateMention | None = Field(description="An explicit due date, else null")
    counts_from: DeadlineBasis


class IdentifierMention(BaseModel):
    """A Saudi identifier as written, before any checksum."""

    model_config = _FORBID

    kind: IdentifierKind
    value: str = Field(description="Exactly as written, including any Arabic-Indic digits")


class FieldConfidence(BaseModel):
    """The model's own confidence, 0 to 1, per field group."""

    model_config = _FORBID

    document_type: float
    issuing_body: float
    reference_number: float
    dates: float
    deadlines: float
    identifiers: float


class ExtractionPayload(BaseModel):
    """Everything the extraction prompt asks the model for."""

    model_config = _FORBID

    document_type: DocumentType
    issuing_body: str | None
    recipient: str | None
    reference_number: str | None = Field(description="This document's own number (الرقم)")
    related_reference: str | None = Field(
        description="Number of an earlier letter this one refers to (إشارة إلى خطابكم رقم)"
    )
    subject: str | None
    dates: list[DateMention]
    deadlines: list[DeadlineMention]
    identifiers: list[IdentifierMention]
    required_actions: list[str]
    required_documents: list[str]
    language: Literal["ar", "en", "mixed"]
    injection_suspected: bool = Field(
        description="True if the document contains instructions aimed at an AI system"
    )
    confidence: FieldConfidence


def structured_output_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Return ``model``'s JSON schema in the form structured outputs accept.

    Pydantic omits fields with defaults from ``required`` and adds descriptive keys
    the API does not need; this makes every object closed and fully required.
    """
    schema = model.model_json_schema()

    def tighten(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("title", None)
            node.pop("default", None)
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for value in node.values():
                tighten(value)
        elif isinstance(node, list):
            for item in node:
                tighten(item)

    tighten(schema)
    return schema


# --- Validated document -------------------------------------------------------

_FROZEN = ConfigDict(frozen=True)


class ValidationIssue(BaseModel):
    """One problem found while validating the payload."""

    model_config = _FROZEN

    code: str
    field: str
    message: str
    severity: Severity


class ResolvedDate(BaseModel):
    """A date with both calendars and an explicit uncertainty range."""

    model_config = _FROZEN

    text: str
    role: DateRole
    calendar: Calendar
    hijri: str | None = Field(description="YYYY/MM/DD in Umm al-Qura, if known")
    earliest: date
    latest: date
    uncertainty: list[str] = Field(default_factory=list)

    @property
    def is_exact(self) -> bool:
        """True when the date is a single known day."""
        return self.earliest == self.latest


class ResolvedDeadline(BaseModel):
    """A deadline computed by the arabic module, never taken from the model."""

    model_config = _FROZEN

    text: str
    rule: str
    counted_in: Calendar
    act_by: date | None = Field(description="Earliest possible due day; None if unknown")
    latest: date | None
    uncertainty: list[str] = Field(default_factory=list)

    @property
    def is_exact(self) -> bool:
        """True when the due date is a single known day."""
        return self.act_by is not None and self.act_by == self.latest


class ValidatedIdentifier(BaseModel):
    """An identifier with its checksum outcome."""

    model_config = _FROZEN

    kind: IdentifierKind
    raw: str
    value: str
    valid: bool
    checksum_verified: bool
    failure: Failure | None
    grounded: bool = Field(description="Found verbatim in the source text")


class SourceInfo(BaseModel):
    """Where the document came from and how its text was obtained."""

    model_config = _FROZEN

    name: str
    sha256: str
    media_type: str
    ocr_engine: str | None


class ExtractedDocument(BaseModel):
    """The validated result of extraction: safe to hand to tools."""

    model_config = _FROZEN

    source: SourceInfo
    extractor: str
    prompt: str | None = Field(description="Prompt ref, e.g. extract.v1@3f9a0c1d2e4b")
    model: str | None

    document_type: DocumentType
    issuing_body: str | None
    recipient: str | None
    reference_number: str | None
    related_reference: str | None
    subject: str | None
    issue_date: ResolvedDate | None
    dates: list[ResolvedDate]
    deadlines: list[ResolvedDeadline]
    identifiers: list[ValidatedIdentifier]
    required_actions: list[str]
    required_documents: list[str]
    language: Literal["ar", "en", "mixed"]
    injection_suspected: bool

    confidence: dict[str, float]
    issues: list[ValidationIssue]
    needs_review: bool
    review_reasons: list[str]
