"""Tool 2: turn a validated deadline into a calendar entry.

The due date is never taken from the model: it was computed by the arabic module
during validation, with its uncertainty range. This tool keeps that range, renders
the date in both calendars, and marks the entry as needing confirmation whenever
the date is approximate or the agent was told it is not confident enough.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from muaqqib.arabic.dates import Calendar, HijriRangeError, to_hijri
from muaqqib.schemas.document import ExtractedDocument
from muaqqib.tools import ToolError

DEFAULT_REMINDER_DAYS: Final = 3


class EntryStatus(StrEnum):
    """Whether a person needs to look at the entry before relying on it."""

    CONFIRMED = "confirmed"
    NEEDS_CONFIRMATION = "needs_confirmation"


class CreateDeadlineArgs(BaseModel):
    """Arguments of :func:`create_deadline`."""

    model_config = ConfigDict(frozen=True)

    document: ExtractedDocument
    deadline_index: int = Field(default=0, ge=0)
    needs_confirmation: bool = False
    reminder_days: int = Field(default=DEFAULT_REMINDER_DAYS, ge=0, le=60)


class DeadlineEntry(BaseModel):
    """A calendar entry for one deadline."""

    model_config = ConfigDict(frozen=True)

    title: str
    act_by: date
    """The earliest day the deadline could fall on: the safe day to act by."""
    latest: date
    act_by_hijri: str | None
    counted_in: Calendar
    rule: str
    source_text: str
    status: EntryStatus
    reasons: list[str]
    remind_on: date
    document_id: str
    reference_number: str | None

    @property
    def is_exact(self) -> bool:
        """True when the due date is a single known day."""
        return self.act_by == self.latest

    def to_ics(self, now: datetime | None = None) -> str:
        """Render as a one-event iCalendar (RFC 5545) file; see :func:`to_calendar`."""
        return to_calendar([self], now)

    def vevent(self, stamp: str) -> list[str]:
        """The VEVENT lines of this entry, stamped with ``stamp`` (UTC, basic format)."""
        rule = hashlib.sha256(f"{self.rule}|{self.source_text}".encode()).hexdigest()[:8]
        uid = f"{self.document_id[:16]}-{self.act_by:%Y%m%d}-{rule}@muaqqib"
        description = f"{self.source_text} ({self.rule}; {self.status})"
        if not self.is_exact:
            description += f" — may fall as late as {self.latest.isoformat()}"
        return [
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTAMP:{stamp}",
            f"DTSTART;VALUE=DATE:{self.act_by:%Y%m%d}",
            f"DTEND;VALUE=DATE:{self.act_by + timedelta(days=1):%Y%m%d}",
            f"SUMMARY:{_ics_escape(self.title)}",
            f"DESCRIPTION:{_ics_escape(description)}",
            "BEGIN:VALARM",
            "ACTION:DISPLAY",
            f"TRIGGER:{_reminder_trigger((self.act_by - self.remind_on).days)}",
            f"DESCRIPTION:{_ics_escape(self.title)}",
            "END:VALARM",
            "END:VEVENT",
        ]


def to_calendar(entries: Iterable[DeadlineEntry], now: datetime | None = None) -> str:
    """Render deadlines as one iCalendar (RFC 5545) file of all-day events with reminders.

    Each event's UID is stable for the same document, day and rule, so importing the
    file again updates events instead of duplicating them.
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//muaqqib//deadline//AR"]
    for entry in entries:
        lines.extend(entry.vevent(stamp))
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines) + "\r\n"


def _reminder_trigger(days_before: int) -> str:
    """A trigger relative to the all-day event's start: 09:00 ``days_before`` days earlier."""
    return "PT9H" if days_before <= 0 else f"-P{days_before - 1}DT15H"


def _ics_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace(";", r"\;").replace(",", r"\,").replace("\n", r"\n")


def _hijri(day: date) -> str | None:
    try:
        return f"{to_hijri(day)}هـ"
    except HijriRangeError:
        return None


def create_deadline(args: CreateDeadlineArgs) -> DeadlineEntry:
    """Build the calendar entry for ``args.document.deadlines[args.deadline_index]``.

    Raises:
        ToolError: If there is no such deadline, or it could not be dated.
    """
    doc = args.document
    if args.deadline_index >= len(doc.deadlines):
        msg = f"document has {len(doc.deadlines)} deadline(s); no index {args.deadline_index}"
        raise ToolError(msg)
    deadline = doc.deadlines[args.deadline_index]
    if deadline.act_by is None or deadline.latest is None:
        msg = f"deadline {deadline.text!r} could not be dated; a person must set it"
        raise ToolError(msg)
    reasons = list(deadline.uncertainty)
    if not deadline.is_exact:
        reasons.append(
            f"approximate: due between {deadline.act_by.isoformat()} and "
            f"{deadline.latest.isoformat()}; act by the earlier date"
        )
    if args.needs_confirmation:
        reasons.append("the agent was not confident enough to confirm this date")
    status = (
        EntryStatus.NEEDS_CONFIRMATION
        if args.needs_confirmation or not deadline.is_exact
        else EntryStatus.CONFIRMED
    )
    subject = doc.subject or doc.reference_number or doc.source.name
    return DeadlineEntry(
        title=f"مهلة: {subject}",
        act_by=deadline.act_by,
        latest=deadline.latest,
        act_by_hijri=_hijri(deadline.act_by),
        counted_in=deadline.counted_in,
        rule=deadline.rule,
        source_text=deadline.text,
        status=status,
        reasons=reasons,
        remind_on=deadline.act_by - timedelta(days=args.reminder_days),
        document_id=doc.source.sha256,
        reference_number=doc.reference_number,
    )
