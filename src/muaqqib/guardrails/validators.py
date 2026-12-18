"""Turn a model's :class:`ExtractionPayload` into a trusted :class:`ExtractedDocument`.

This is the "Pydantic disposes" half of README section 3. The payload has already
passed schema validation; here every value is checked against the arabic module
and against the source text itself:

* **Grounding.** Reference numbers, dates and identifiers must appear in the source
  text (after normalization). A value the model cannot point to is flagged.
* **Dates.** The verbatim text is re-parsed and wins over the model's numbers. Hijri
  dates resolve through Umm al-Qura with their uncertainty range; a Hijri and a
  Gregorian issue date that disagree are reported as a conflict.
* **Deadlines** are computed here, never taken from the model.
* **Identifiers** are checksum-validated (README section 5.5). A failure means the
  OCR or the model misread a digit.
* **Confidence** reported by the model is capped wherever validation found a
  problem, and anything below the review threshold sends the document to a person.
* **OCR agreement.** On a scan read by several engines, the reference number, the
  dates, the counted deadline and every identifier must appear in at least two of
  the engines' own readings (:mod:`muaqqib.guardrails.ocr_agreement`). A digit the
  merge had to pick between engines can pass every format check and still be wrong.
* **Unread identifiers.** A line that names an identifier field and carries digits
  must yield an identifier (:mod:`muaqqib.guardrails.unread_identifiers`): OCR that
  garbles an IBAN past recognition otherwise leaves no trace at all.
* **Prompt injection.** The source text, and every OCR engine's own reading of a
  scan, is scanned for instructions aimed at an AI
  (:mod:`muaqqib.guardrails.injection`) whatever the model said, so a model that
  was persuaded by the letter cannot clear the flag.
* **Truncation.** A letter whose body opens but never reaches its sign-off
  (:mod:`muaqqib.guardrails.truncation`) is sent to a person: the cut part may hold
  the deadline or the documents asked for.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Final

from muaqqib.arabic.dates import (
    Calendar,
    DateResolution,
    HijriDate,
    HijriRangeError,
    add_days,
    parse_gregorian,
    parse_hijri,
    to_gregorian,
    to_hijri,
)
from muaqqib.arabic.identifiers import (
    Failure,
    IdentifierKind,
    ValidationResult,
    validate_commercial_registration,
    validate_iban,
    validate_iqama,
    validate_national_id,
    validate_vat,
)
from muaqqib.arabic.normalize import normalize_for_matching
from muaqqib.guardrails.injection import scan_for_injection
from muaqqib.guardrails.ocr_agreement import unconfirmed_fields
from muaqqib.guardrails.truncation import scan_for_truncation
from muaqqib.guardrails.unread_identifiers import scan_for_unread_identifiers
from muaqqib.schemas.document import (
    DateMention,
    DateRole,
    DeadlineBasis,
    DeadlineMention,
    ExtractedDocument,
    ExtractionPayload,
    ResolvedDate,
    ResolvedDeadline,
    Severity,
    SourceInfo,
    ValidatedIdentifier,
    ValidationIssue,
)

DEFAULT_REVIEW_THRESHOLD: Final = 0.7
MAX_DEADLINE_DAYS: Final = 3650

VALIDATORS: Final[dict[IdentifierKind, Callable[[str], ValidationResult]]] = {
    IdentifierKind.NATIONAL_ID: validate_national_id,
    IdentifierKind.IQAMA: validate_iqama,
    IdentifierKind.COMMERCIAL_REGISTRATION: validate_commercial_registration,
    IdentifierKind.VAT: validate_vat,
    IdentifierKind.IBAN: validate_iban,
}

_SPACE: Final = re.compile(r"\s+")
_DATE_SUFFIX: Final = re.compile(r"\s*(?:هـ|ه|م)\s*\.?$")


def _canonical(text: str) -> str:
    """Normalize for grounding: orthography, digits, case and all whitespace."""
    return _SPACE.sub("", normalize_for_matching(text)).casefold()


def is_grounded(snippet: str, source_text: str | None) -> bool:
    """True if ``snippet`` occurs in ``source_text`` once both are normalized.

    With no source text (nothing to check against) every snippet counts as grounded.

    Example:
        >>> is_grounded("١٤٤٧/٠٦/١٥هـ", "وتاريخ 1447/06/15 هـ")
        True
        >>> is_grounded("REF-2024/118", "خطابكم رقم REF-2024/117")
        False
    """
    if source_text is None:
        return True
    needle = _canonical(snippet)
    if not needle:
        return False
    haystack = _canonical(source_text)
    if needle in haystack:
        return True
    # Dates are often written with the suffix detached or omitted; retry without it.
    bare = _canonical(_DATE_SUFFIX.sub("", snippet))
    return bool(bare) and bare in haystack


@dataclass(slots=True)
class _Collector:
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(self, code: str, field_name: str, message: str, severity: Severity) -> None:
        self.issues.append(
            ValidationIssue(code=code, field=field_name, message=message, severity=severity)
        )

    def has(self, field_prefix: str, severity: Severity = Severity.ERROR) -> bool:
        return any(i.field.startswith(field_prefix) and i.severity is severity for i in self.issues)

    def has_any(self, field_prefix: str) -> bool:
        return any(
            i.field.startswith(field_prefix) and i.severity is not Severity.INFO
            for i in self.issues
        )


# --- Dates --------------------------------------------------------------------


def _hijri_text(gregorian: date, where: str, out: _Collector) -> str | None:
    """The Hijri form of a Gregorian date, or None outside the Umm al-Qura table."""
    try:
        return str(to_hijri(gregorian))
    except HijriRangeError:
        out.add(
            "hijri_out_of_range",
            where,
            f"{gregorian} is outside the Umm al-Qura table; kept without a Hijri form",
            Severity.WARNING,
        )
        return None


def _resolve_date(
    mention: DateMention, where: str, source_text: str | None, out: _Collector
) -> ResolvedDate | None:
    if not is_grounded(mention.text, source_text):
        out.add(
            "ungrounded", where, f"date {mention.text!r} not found in the source", Severity.WARNING
        )
    year, month, day = mention.year, mention.month, mention.day
    parse = parse_hijri if mention.calendar is Calendar.HIJRI else parse_gregorian
    try:
        parsed = parse(mention.text)
    except ValueError:
        out.add(
            "date_unparsed",
            where,
            f"could not re-read {mention.text!r}; using the model's numbers",
            Severity.WARNING,
        )
    else:
        written = (parsed.year, parsed.month, parsed.day)
        if written != (year, month, day):
            out.add(
                "date_mismatch",
                where,
                f"model read {year}/{month}/{day} but the text says "
                f"{written[0]}/{written[1]}/{written[2]}; using the text",
                Severity.WARNING,
            )
            year, month, day = written
    try:
        if mention.calendar is Calendar.HIJRI:
            hijri = HijriDate(year, month, day)
            resolution = to_gregorian(hijri)
            hijri_text: str | None = str(hijri)
        else:
            gregorian = date(year, month, day)
            resolution = DateResolution.exact(gregorian)
            hijri_text = _hijri_text(gregorian, where, out)
    except (ValueError, OverflowError) as exc:  # ValueError includes HijriRangeError
        out.add(
            "date_invalid", where, f"{mention.text!r} is not a valid date: {exc}", Severity.ERROR
        )
        return None
    return ResolvedDate(
        text=mention.text,
        role=mention.role,
        calendar=mention.calendar,
        hijri=hijri_text,
        earliest=resolution.earliest,
        latest=resolution.latest,
        uncertainty=sorted(str(reason) for reason in resolution.reasons),
    )


def _overlaps(a: ResolvedDate, b: ResolvedDate, slack_days: int = 1) -> bool:
    """True if two resolved dates can be the same day, allowing sighting slack."""
    return (
        abs((a.earliest - b.latest).days) <= slack_days
        or abs((b.earliest - a.latest).days) <= slack_days
        or (a.earliest <= b.latest and b.earliest <= a.latest)
    )


def _pick_issue_date(dates: list[ResolvedDate], out: _Collector) -> ResolvedDate | None:
    issue_dates = [d for d in dates if d.role is DateRole.ISSUE]
    if not issue_dates:
        return None
    primary = next((d for d in issue_dates if d.calendar is Calendar.HIJRI), issue_dates[0])
    for other in issue_dates:
        if other is not primary and not _overlaps(primary, other):
            out.add(
                "date_conflict",
                "issue_date",
                f"issue dates {primary.text!r} and {other.text!r} disagree",
                Severity.ERROR,
            )
    return primary


# --- Deadlines ----------------------------------------------------------------


def _resolve_deadline(
    mention: DeadlineMention,
    where: str,
    issue_date: ResolvedDate | None,
    source_text: str | None,
    out: _Collector,
) -> ResolvedDeadline | None:
    if mention.due_date is not None:
        due = _resolve_date(mention.due_date, f"{where}.due_date", source_text, out)
        if due is None:
            return None
        return ResolvedDeadline(
            text=mention.text,
            rule="explicit date",
            counted_in=due.calendar,
            act_by=due.earliest,
            latest=due.latest,
            uncertainty=due.uncertainty,
        )
    if mention.days is None:
        out.add(
            "deadline_unparsed",
            where,
            f"no day count or date in {mention.text!r}",
            Severity.WARNING,
        )
        return ResolvedDeadline(
            text=mention.text,
            rule="unknown",
            counted_in=Calendar.GREGORIAN,
            act_by=None,
            latest=None,
        )
    if not 0 < mention.days <= MAX_DEADLINE_DAYS:
        out.add("deadline_invalid", where, f"implausible day count {mention.days}", Severity.ERROR)
        return None
    rule = f"{mention.days} days from {mention.counts_from}"
    if mention.counts_from is not DeadlineBasis.ISSUE_DATE or issue_date is None:
        reason = (
            "counts from receipt, which the document cannot show"
            if mention.counts_from is DeadlineBasis.RECEIPT
            else "no issue date to count from"
        )
        out.add("deadline_unanchored", where, f"{rule}: {reason}", Severity.WARNING)
        return ResolvedDeadline(
            text=mention.text, rule=rule, counted_in=Calendar.GREGORIAN, act_by=None, latest=None
        )
    issued = DateResolution(issue_date.earliest, issue_date.latest)
    deadline = add_days(issued, mention.days)
    return ResolvedDeadline(
        text=mention.text,
        rule=rule,
        counted_in=deadline.counted_in,
        act_by=deadline.act_by,
        latest=deadline.due.latest,
        uncertainty=issue_date.uncertainty,
    )


# --- Identifiers --------------------------------------------------------------


def _validate_identifier(
    kind: IdentifierKind, raw: str, where: str, source_text: str | None, out: _Collector
) -> ValidatedIdentifier:
    result = VALIDATORS[kind](raw)
    grounded = is_grounded(raw, source_text)
    if not grounded:
        out.add("ungrounded", where, f"{kind} {raw!r} not found in the source", Severity.WARNING)
    if result.failure is Failure.BAD_CHECKSUM:
        out.add(
            "identifier_checksum",
            where,
            f"{kind} fails its checksum: a digit was likely misread",
            Severity.ERROR,
        )
    elif result.failure is not None:
        out.add("identifier_format", where, f"{kind} rejected: {result.failure}", Severity.ERROR)
    return ValidatedIdentifier(
        kind=kind,
        raw=raw,
        value=result.value,
        valid=result.is_valid,
        checksum_verified=result.checksum_verified,
        failure=result.failure,
        grounded=grounded,
    )


# --- Assembly -----------------------------------------------------------------


def _check_text_field(
    name: str, value: str | None, source_text: str | None, out: _Collector
) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    if not is_grounded(value, source_text):
        out.add("ungrounded", name, f"{value!r} not found in the source", Severity.WARNING)
    return value


def _clean_list(items: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        text = item.strip()
        key = _canonical(text)
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


def _confidence(payload: ExtractionPayload, out: _Collector) -> dict[str, float]:
    raw = payload.confidence.model_dump()
    conf = {name: min(max(float(value), 0.0), 1.0) for name, value in raw.items()}
    caps = {
        "reference_number": 0.4 if out.has_any("reference_number") else 1.0,
        "issuing_body": 0.5 if out.has_any("issuing_body") else 1.0,
        "dates": 0.3
        if out.has("dates") or out.has("issue_date")
        else 0.6
        if out.has_any("dates")
        else 1.0,
        "deadlines": 0.3 if out.has("deadlines") else 0.6 if out.has_any("deadlines") else 1.0,
        "identifiers": 0.2
        if out.has("identifiers")
        else 0.6
        if out.has_any("identifiers")
        else 1.0,
    }
    for name, cap in caps.items():
        conf[name] = min(conf[name], cap)
    return conf


_DATE_DIGITS: Final = re.compile(r"[^0-9٠-٩۰-۹/\-.]")
_THROUGH_LAST_DIGIT: Final = re.compile(r"^.*[0-9٠-٩۰-۹]")


def _key_values(
    payload: ExtractionPayload, identifiers: Sequence[ValidatedIdentifier]
) -> dict[str, list[str]]:
    """The values an action could depend on, as OCR would have to read them.

    An identifier whose checksum passed is left out: a misread digit would have
    failed it, and an IBAN rebuilt from scattered pieces is in no single reading.
    """
    deadlines = [
        match.group(0)
        for mention in payload.deadlines
        if mention.due_date is None and (match := _THROUGH_LAST_DIGIT.match(mention.text))
    ]
    return {
        "reference_number": [payload.reference_number] if payload.reference_number else [],
        "dates": [_DATE_DIGITS.sub("", mention.text) for mention in payload.dates],
        "deadlines": deadlines,
        "identifiers": [i.raw for i in identifiers if not i.checksum_verified],
    }


def _check_agreement(
    payload: ExtractionPayload,
    identifiers: Sequence[ValidatedIdentifier],
    readings: Sequence[str],
    out: _Collector,
) -> None:
    check = unconfirmed_fields(_key_values(payload, identifiers), readings)
    for name in dict.fromkeys(check.fields):
        out.add("ocr_unconfirmed", name, check.describe(name), Severity.ERROR)


def validate_payload(  # noqa: PLR0913 - keyword-only provenance fields
    payload: ExtractionPayload,
    *,
    source: SourceInfo,
    source_text: str | None,
    extractor: str,
    prompt: str | None = None,
    model: str | None = None,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    ocr_warnings: Sequence[str] = (),
    ocr_readings: Sequence[str] = (),
) -> ExtractedDocument:
    """Validate a schema-valid payload against the arabic module and its source text.

    Never raises for bad content: every problem becomes a :class:`ValidationIssue`
    and, where it matters, a reason for human review. ``ocr_warnings`` are what the
    OCR engine noticed in its own reading; each one sends the document to a person.
    ``ocr_readings`` are the engines' separate transcriptions of a merged scan; a key
    value too few of them contain sends the document to a person too.
    """
    out = _Collector()
    for warning in ocr_warnings:
        out.add("ocr_disagreement", "reference_number", warning, Severity.ERROR)
    reference = _check_text_field("reference_number", payload.reference_number, source_text, out)
    related = _check_text_field("related_reference", payload.related_reference, source_text, out)
    issuing_body = _check_text_field("issuing_body", payload.issuing_body, source_text, out)

    dates = [
        resolved
        for index, mention in enumerate(payload.dates)
        if (resolved := _resolve_date(mention, f"dates[{index}]", source_text, out))
    ]
    issue_date = _pick_issue_date(dates, out)
    deadlines = [
        deadline
        for index, mention in enumerate(payload.deadlines)
        if (
            deadline := _resolve_deadline(
                mention, f"deadlines[{index}]", issue_date, source_text, out
            )
        )
    ]
    identifiers = [
        _validate_identifier(m.kind, m.value, f"identifiers[{index}]", source_text, out)
        for index, m in enumerate(payload.identifiers)
    ]
    unread = (
        scan_for_unread_identifiers(source_text, (m.value for m in payload.identifiers))
        if source_text
        else None
    )
    if unread is not None and unread.found:
        out.add("identifier_unread", "identifiers", unread.describe(), Severity.ERROR)
    _check_agreement(payload, identifiers, ocr_readings, out)
    confidence = _confidence(payload, out)

    # The model's own flag, and a model-free scan that a persuaded model cannot switch off.
    # Every OCR reading is scanned too: the merge can replace a line one engine read
    # cleanly (an English instruction) with another engine's garbled reading of it.
    scan = next(
        (
            found
            for text in (source_text, *ocr_readings)
            if text and (found := scan_for_injection(text)).suspected
        ),
        scan_for_injection(source_text) if source_text else None,
    )
    if scan is not None and scan.suspected:
        out.add("injection_pattern", "source_text", scan.describe(), Severity.WARNING)
    injection_suspected = payload.injection_suspected or bool(scan and scan.suspected)
    cut = scan_for_truncation(source_text) if source_text else None
    if cut is not None and cut.truncated:
        out.add("truncated", "source_text", cut.describe(), Severity.ERROR)

    reasons: list[str] = []
    if injection_suspected:
        reasons.append("document contains instructions aimed at an AI system")
    reasons.extend(
        sorted(
            {
                f"{i.code} in {i.field.split('[')[0]}"
                for i in out.issues
                if i.severity is Severity.ERROR
            }
        )
    )
    reasons.extend(
        f"low confidence in {name} ({value:.2f})"
        for name, value in sorted(confidence.items())
        if value < review_threshold
    )
    for deadline in deadlines:
        if deadline.act_by is None:
            reasons.append(f"deadline could not be dated: {deadline.rule}")
        elif not deadline.is_exact:
            reasons.append(f"deadline is approximate: {deadline.act_by} to {deadline.latest}")

    return ExtractedDocument(
        source=source,
        extractor=extractor,
        prompt=prompt,
        model=model,
        document_type=payload.document_type,
        issuing_body=issuing_body,
        recipient=payload.recipient.strip() if payload.recipient else None,
        reference_number=reference,
        related_reference=related,
        subject=payload.subject.strip() if payload.subject else None,
        issue_date=issue_date,
        dates=dates,
        deadlines=deadlines,
        identifiers=identifiers,
        required_actions=_clean_list(payload.required_actions),
        required_documents=_clean_list(payload.required_documents),
        language=payload.language,
        injection_suspected=injection_suspected,
        confidence=confidence,
        issues=out.issues,
        needs_review=bool(reasons),
        review_reasons=reasons,
    )
