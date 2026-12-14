"""Hijri and Gregorian dates, with uncertainty made explicit (README section 5.4).

Conversion uses the Umm al-Qura calendar (via ``hijridate``), which is the official,
*computed* calendar for Saudi administrative correspondence. For a letter dated in
Umm al-Qura, conversion is exact. Uncertainty enters in three ways, and each one is
reported instead of hidden:

1. **Sighting-based dates.** A writer whose month began by moon sighting can be one
   day off from Umm al-Qura in either direction (:attr:`HijriBasis.SIGHTING`).
2. **Day 30 of a 29-day month.** Umm al-Qura says the month had 29 days, so the
   writer counted differently (or OCR misread a digit). The date is either the 29th
   or the day after it.
3. **Month arithmetic that lands past the end of a month.** "One month after the
   30th" has no exact answer; the result is clamped to the month's last day.

Every conversion therefore returns a :class:`DateResolution` (an earliest-latest
range plus reasons) rather than a single ``date``. A deadline that might be wrong by
a day is flagged as approximate, and :attr:`Deadline.act_by` always gives the
earliest possible due date so nothing is missed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum
from typing import Final

from hijridate import Gregorian, Hijri

from muaqqib.arabic.bidi import strip_bidi_controls
from muaqqib.arabic.normalize import strip_tatweel, to_western_digits

HIJRI_MIN_YEAR: Final = 1343
HIJRI_MAX_YEAR: Final = 1500
_ONE_DAY: Final = timedelta(days=1)


class HijriRangeError(ValueError):
    """Raised for dates outside the Umm al-Qura table (1343-1500 AH, 1924-2077 CE)."""


class Calendar(StrEnum):
    """The calendar a date or a deadline was counted in."""

    HIJRI = "hijri"
    GREGORIAN = "gregorian"


class HijriBasis(StrEnum):
    """How the month starts behind a Hijri date were determined."""

    UMM_AL_QURA = "umm_al_qura"
    """Computed official calendar. Used by government correspondence."""
    SIGHTING = "sighting"
    """Moon sighting. May differ from Umm al-Qura by one day either way."""


class Uncertainty(StrEnum):
    """Why a date could not be pinned to a single day."""

    SIGHTING_BASIS = "sighting_basis"
    DAY_30_IN_29_DAY_MONTH = "day_30_in_29_day_month"
    CLAMPED_TO_MONTH_END = "clamped_to_month_end"


@dataclass(frozen=True, slots=True, order=True)
class HijriDate:
    """A Hijri calendar date as written. Validity against Umm al-Qura is checked on use."""

    year: int
    month: int
    day: int

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            msg = f"Hijri month must be 1-12, got {self.month}"
            raise ValueError(msg)
        if not 1 <= self.day <= 30:
            msg = f"Hijri day must be 1-30, got {self.day}"
            raise ValueError(msg)

    def __str__(self) -> str:
        return f"{self.year:04d}/{self.month:02d}/{self.day:02d}"


@dataclass(frozen=True, slots=True)
class DateResolution:
    """A Gregorian date known to lie in ``[earliest, latest]``, with the reasons why."""

    earliest: date
    latest: date
    reasons: frozenset[Uncertainty] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.latest < self.earliest:
            msg = f"latest {self.latest} is before earliest {self.earliest}"
            raise ValueError(msg)

    @classmethod
    def exact(cls, day: date) -> DateResolution:
        """Build a resolution with no uncertainty."""
        return cls(day, day)

    @property
    def is_exact(self) -> bool:
        """True when the range is a single day."""
        return self.earliest == self.latest

    def __contains__(self, day: object) -> bool:
        return isinstance(day, date) and self.earliest <= day <= self.latest

    def shift(self, days: int) -> DateResolution:
        """Move both ends by a number of days, keeping the reasons."""
        delta = timedelta(days=days)
        return DateResolution(self.earliest + delta, self.latest + delta, self.reasons)

    def widen(self, before: int, after: int, reason: Uncertainty) -> DateResolution:
        """Extend the range by days on each side and record why."""
        return DateResolution(
            self.earliest - timedelta(days=before),
            self.latest + timedelta(days=after),
            self.reasons | {reason},
        )


# --- Conversion ---------------------------------------------------------------


def _check_year(year: int) -> None:
    if not HIJRI_MIN_YEAR <= year <= HIJRI_MAX_YEAR:
        msg = f"Hijri year {year} is outside the Umm al-Qura table"
        msg += f" ({HIJRI_MIN_YEAR}-{HIJRI_MAX_YEAR})"
        raise HijriRangeError(msg)


def hijri_month_length(year: int, month: int) -> int:
    """Return 29 or 30: the length of a Hijri month in the Umm al-Qura calendar."""
    _check_year(year)
    return int(Hijri(year, month, 1).month_length())


def _uq_to_gregorian(year: int, month: int, day: int) -> date:
    return date(*Hijri(year, month, day).to_gregorian().datetuple())


def to_gregorian(
    hijri: HijriDate,
    basis: HijriBasis = HijriBasis.UMM_AL_QURA,
) -> DateResolution:
    """Convert a Hijri date to the Gregorian day (or days) it can mean.

    Raises:
        HijriRangeError: If the year is outside the Umm al-Qura table.

    Example:
        >>> result = to_gregorian(HijriDate(1447, 6, 15))
        >>> result.earliest, result.is_exact
        (datetime.date(2025, 12, 6), True)
        >>> sorted(to_gregorian(HijriDate(1447, 6, 30)).reasons)
        [<Uncertainty.DAY_30_IN_29_DAY_MONTH: 'day_30_in_29_day_month'>]
    """
    length = hijri_month_length(hijri.year, hijri.month)
    if hijri.day <= length:
        result = DateResolution.exact(_uq_to_gregorian(hijri.year, hijri.month, hijri.day))
    else:  # day 30 written for a month Umm al-Qura gives 29 days
        day_29 = _uq_to_gregorian(hijri.year, hijri.month, 29)
        result = DateResolution(
            day_29, day_29 + _ONE_DAY, frozenset({Uncertainty.DAY_30_IN_29_DAY_MONTH})
        )
    if basis is HijriBasis.SIGHTING:
        result = result.widen(1, 1, Uncertainty.SIGHTING_BASIS)
    return result


def to_hijri(day: date) -> HijriDate:
    """Convert a Gregorian date to its Umm al-Qura Hijri date (always exact)."""
    try:
        h = Gregorian(day.year, day.month, day.day).to_hijri()
    except OverflowError as exc:
        raise HijriRangeError(str(exc)) from exc
    return HijriDate(h.year, h.month, h.day)


# --- Deadline arithmetic ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Deadline:
    """A due date computed from an issue date, with the calendar it was counted in."""

    issued: DateResolution
    due: DateResolution
    counted_in: Calendar
    rule: str

    @property
    def act_by(self) -> date:
        """The earliest day the deadline could fall on: the safe day to act by."""
        return self.due.earliest

    @property
    def is_exact(self) -> bool:
        """True when the due date is a single known day."""
        return self.due.is_exact


def add_days(issued: DateResolution, days: int) -> Deadline:
    """Deadline ``days`` days after the issue date (e.g. "خلال ١٥ يوماً من تاريخه").

    Days are the same in both calendars, so this adds no uncertainty of its own; the
    count is recorded as Gregorian because the result is a Gregorian range.
    """
    return Deadline(issued, issued.shift(days), Calendar.GREGORIAN, f"{days} days")


def _add_months(year: int, month: int, months: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) + months
    return index // 12, index % 12 + 1


def add_hijri_months(
    issued: HijriDate,
    months: int,
    basis: HijriBasis = HijriBasis.UMM_AL_QURA,
) -> Deadline:
    """Deadline ``months`` Hijri months after a Hijri issue date (e.g. "خلال شهرين").

    The due date keeps the day of month. If the target month is too short, the day
    is clamped to the month's last day and the result is flagged.
    """
    year, month = _add_months(issued.year, issued.month, months)
    length = hijri_month_length(year, month)
    due_hijri = HijriDate(year, month, min(issued.day, length))
    due = to_gregorian(due_hijri, basis)
    if issued.day > length:
        due = due.widen(0, issued.day - length, Uncertainty.CLAMPED_TO_MONTH_END)
    unit = "month" if abs(months) == 1 else "months"
    return Deadline(to_gregorian(issued, basis), due, Calendar.HIJRI, f"{months} Hijri {unit}")


def add_gregorian_months(issued: date, months: int) -> Deadline:
    """Deadline ``months`` Gregorian months after a Gregorian issue date.

    Clamps to the last day of a shorter month (31 January + 1 month = 28/29 February)
    and flags it, since such a deadline could also be read as 1/2 March.
    """
    year, month = _add_months(issued.year, issued.month, months)
    last_day = (date(year + month // 12, month % 12 + 1, 1) - _ONE_DAY).day
    due = DateResolution.exact(date(year, month, min(issued.day, last_day)))
    if issued.day > last_day:
        due = due.widen(0, issued.day - last_day, Uncertainty.CLAMPED_TO_MONTH_END)
    unit = "month" if abs(months) == 1 else "months"
    return Deadline(
        DateResolution.exact(issued), due, Calendar.GREGORIAN, f"{months} Gregorian {unit}"
    )


# --- Parsing ------------------------------------------------------------------

_SEP = r"\s*[/\-.]\s*"
_HIJRI_YMD: Final = re.compile(rf"^(\d{{4}}){_SEP}(\d{{1,2}}){_SEP}(\d{{1,2}})$")
_HIJRI_DMY: Final = re.compile(rf"^(\d{{1,2}}){_SEP}(\d{{1,2}}){_SEP}(\d{{4}})$")
_MAX_DATE_LENGTH: Final = 64  # longer input is not a date; also bounds regex work
_HIJRI_SUFFIX: Final = re.compile(r"\s*ه\s*\.?$")  # هـ once tatweel is stripped


def parse_hijri(text: str) -> HijriDate:
    """Parse a written Hijri date such as ``١٤٤٧/٠٦/١٥هـ`` or ``15-6-1447 ه``.

    Accepts Arabic-Indic, Persian or Western digits; ``/``, ``-`` or ``.`` separators;
    year-first or day-first order; an optional هـ suffix; and stray bidi marks.

    Raises:
        ValueError: If the text is not a Hijri date.

    Example:
        >>> parse_hijri("١٤٤٧/٠٦/١٥هـ")
        HijriDate(year=1447, month=6, day=15)
    """
    cleaned = strip_tatweel(to_western_digits(strip_bidi_controls(text))).strip()
    if len(cleaned) > _MAX_DATE_LENGTH:
        msg = f"not a Hijri date: input longer than {_MAX_DATE_LENGTH} characters"
        raise ValueError(msg)
    cleaned = _HIJRI_SUFFIX.sub("", cleaned)
    if match := _HIJRI_YMD.match(cleaned):
        year, month, day = (int(g) for g in match.groups())
    elif match := _HIJRI_DMY.match(cleaned):
        day, month, year = (int(g) for g in match.groups())
    else:
        msg = f"not a Hijri date: {text!r}"
        raise ValueError(msg)
    return HijriDate(year, month, day)


_GREGORIAN_SUFFIX: Final = re.compile(r"\s*م\s*\.?$")
_ISO_LIKE: Final = re.compile(rf"^(\d{{4}}){_SEP}(\d{{1,2}}){_SEP}(\d{{1,2}})$")
_DAY_FIRST: Final = re.compile(rf"^(\d{{1,2}}){_SEP}(\d{{1,2}}){_SEP}(\d{{4}})$")
_NAMED_MONTH: Final = re.compile(r"^(\d{1,2})\s+(\S+)\s+(\d{4})$")
_GREGORIAN_MONTHS: Final = {
    "يناير": 1,
    "فبراير": 2,
    "مارس": 3,
    "ابريل": 4,
    "أبريل": 4,
    "إبريل": 4,
    "مايو": 5,
    "يونيو": 6,
    "يوليو": 7,
    "اغسطس": 8,
    "أغسطس": 8,
    "سبتمبر": 9,
    "اكتوبر": 10,
    "أكتوبر": 10,
    "نوفمبر": 11,
    "ديسمبر": 12,
}


def parse_gregorian(text: str) -> date:
    """Parse a written Gregorian date such as ``٢٠٢٥/١٢/٠٦م`` or ``6 ديسمبر 2025م``.

    Accepts the same digits and separators as :func:`parse_hijri`, an optional م
    suffix, and Arabic month names. Numeric dates with the year last are read
    day-first, as Saudi correspondence writes them.

    Raises:
        ValueError: If the text is not a valid Gregorian date.

    Example:
        >>> parse_gregorian("٢٠٢٥/١٢/٠٦م")
        datetime.date(2025, 12, 6)
        >>> parse_gregorian("6 ديسمبر 2025م")
        datetime.date(2025, 12, 6)
    """
    cleaned = strip_tatweel(to_western_digits(strip_bidi_controls(text))).strip()
    if len(cleaned) > _MAX_DATE_LENGTH:
        msg = f"not a Gregorian date: input longer than {_MAX_DATE_LENGTH} characters"
        raise ValueError(msg)
    cleaned = _GREGORIAN_SUFFIX.sub("", cleaned)
    if match := _ISO_LIKE.match(cleaned):
        year, month, day = (int(g) for g in match.groups())
    elif match := _DAY_FIRST.match(cleaned):
        day, month, year = (int(g) for g in match.groups())
    elif (match := _NAMED_MONTH.match(cleaned)) and match.group(2) in _GREGORIAN_MONTHS:
        day, month, year = (
            int(match.group(1)),
            _GREGORIAN_MONTHS[match.group(2)],
            int(match.group(3)),
        )
    else:
        msg = f"not a Gregorian date: {text!r}"
        raise ValueError(msg)
    return date(year, month, day)
