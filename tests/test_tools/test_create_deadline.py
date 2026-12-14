from datetime import date, datetime

import pytest

from muaqqib.arabic.dates import Calendar
from muaqqib.tools import ToolError
from muaqqib.tools.create_deadline import (
    CreateDeadlineArgs,
    EntryStatus,
    create_deadline,
    to_calendar,
)
from tests.fakes import validated_letter


def test_fifteen_days_from_a_hijri_issue_date() -> None:
    entry = create_deadline(CreateDeadlineArgs(document=validated_letter()))
    # ١٤٤٧/٠٦/١٥هـ is 2025-12-06; fifteen days later is 2025-12-21 (١٤٤٧/٠٧/٠١هـ).
    assert entry.act_by == entry.latest == date(2025, 12, 21)
    assert entry.act_by_hijri == "1447/07/01هـ"
    assert entry.status is EntryStatus.CONFIRMED
    assert entry.is_exact
    assert entry.remind_on == date(2025, 12, 18)
    assert entry.counted_in is Calendar.GREGORIAN
    assert entry.title == "مهلة: استكمال متطلبات طلب تجديد الترخيص"
    assert entry.reasons == []


def test_low_confidence_marks_the_entry_for_confirmation() -> None:
    args = CreateDeadlineArgs(document=validated_letter(), needs_confirmation=True, reminder_days=0)
    entry = create_deadline(args)
    assert entry.status is EntryStatus.NEEDS_CONFIRMATION
    assert entry.remind_on == entry.act_by
    assert any("not confident" in r for r in entry.reasons)


def test_day_30_of_a_29_day_month_is_approximate_and_needs_confirmation() -> None:
    # Jumada al-Akhirah 1447 has 29 days in Umm al-Qura, so "30" is ambiguous.
    issue = {
        "text": "١٤٤٧/٠٦/٣٠هـ",
        "calendar": "hijri",
        "year": 1447,
        "month": 6,
        "day": 30,
        "role": "issue",
    }
    text = "التاريخ: ١٤٤٧/٠٦/٣٠هـ\nخلال خمسة عشر يوماً من تاريخه"
    doc = validated_letter(source_text=text, dates=[issue])
    entry = create_deadline(CreateDeadlineArgs(document=doc))
    assert not entry.is_exact
    assert entry.status is EntryStatus.NEEDS_CONFIRMATION
    assert any("approximate" in r for r in entry.reasons)
    assert "may fall as late as" in entry.to_ics()


def test_explicit_due_date() -> None:
    due = {
        "text": "١٤٤٧/٠٧/١٠هـ",
        "calendar": "hijri",
        "year": 1447,
        "month": 7,
        "day": 10,
        "role": "deadline",
    }
    deadline = {
        "text": "في موعد أقصاه ١٤٤٧/٠٧/١٠هـ",
        "days": None,
        "due_date": due,
        "counts_from": "other",
    }
    text = "التاريخ: ١٤٤٧/٠٦/١٥هـ\nيرجى السداد في موعد أقصاه ١٤٤٧/٠٧/١٠هـ"
    doc = validated_letter(source_text=text, deadlines=[deadline])
    entry = create_deadline(CreateDeadlineArgs(document=doc))
    assert entry.act_by_hijri == "1447/07/10هـ"


def test_bad_index_and_undatable_deadline_raise() -> None:
    with pytest.raises(ToolError, match="no index 3"):
        create_deadline(CreateDeadlineArgs(document=validated_letter(), deadline_index=3))
    undated = validated_letter(dates=[])  # 15 days from an unknown issue date
    with pytest.raises(ToolError, match="could not be dated"):
        create_deadline(CreateDeadlineArgs(document=undated))


def test_ics_export_is_rfc5545_shaped_and_escaped() -> None:
    entry = create_deadline(
        CreateDeadlineArgs(document=validated_letter(subject="سداد الرسوم; والغرامات, فوراً"))
    )
    ics = entry.to_ics(now=datetime(2025, 12, 7, 8, 30))
    lines = ics.split("\r\n")
    assert lines[0] == "BEGIN:VCALENDAR"
    assert "DTSTART;VALUE=DATE:20251221" in lines
    assert "DTEND;VALUE=DATE:20251222" in lines
    assert "DTSTAMP:20251207T083000Z" in lines
    assert r"SUMMARY:مهلة: سداد الرسوم\; والغرامات\, فوراً" in lines
    assert "TRIGGER:-P2DT15H" in lines  # 09:00 three days before the due day
    assert ics.endswith("END:VCALENDAR\r\n")


def test_calendar_holds_every_deadline_once_with_distinct_uids() -> None:
    entry = create_deadline(CreateDeadlineArgs(document=validated_letter()))
    same_day = entry.model_copy(
        update={"rule": "explicit due date", "source_text": "قبل ١٤٤٧/٠٧/٠١هـ"}
    )
    ics = to_calendar([entry, same_day], now=datetime(2025, 12, 7, 8, 30))
    assert ics.count("BEGIN:VCALENDAR") == 1
    assert ics.count("BEGIN:VEVENT") == 2
    uids = [line for line in ics.split("\r\n") if line.startswith("UID:")]
    assert len(set(uids)) == 2
    assert to_calendar([entry], now=datetime(2025, 12, 7)) == entry.to_ics(datetime(2025, 12, 7))


@pytest.mark.parametrize(("days", "trigger"), [(0, "PT9H"), (1, "-P0DT15H"), (7, "-P6DT15H")])
def test_reminder_trigger_is_relative_to_the_due_day(days: int, trigger: str) -> None:
    entry = create_deadline(CreateDeadlineArgs(document=validated_letter(), reminder_days=days))
    assert f"TRIGGER:{trigger}" in entry.to_ics().split("\r\n")
