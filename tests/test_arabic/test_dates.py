from datetime import date, timedelta

import pytest

from muaqqib.arabic.dates import (
    Calendar,
    DateResolution,
    HijriBasis,
    HijriDate,
    HijriRangeError,
    Uncertainty,
    add_days,
    add_gregorian_months,
    add_hijri_months,
    hijri_month_length,
    parse_gregorian,
    parse_hijri,
    to_gregorian,
    to_hijri,
)

# Umm al-Qura facts used below (1447 AH):
#   Jumada al-Akhirah (6) has 29 days: 1 = 2025-11-22, 29 = 2025-12-20
#   Ramadan (9) has 30 days and starts 2026-02-18; Shawwal (10) starts 2026-03-20
#   Dhu al-Hijjah (12) has 29 days; 1 Muharram 1448 follows it.


# --- HijriDate ----------------------------------------------------------------


def test_hijri_date_formats_like_official_letters() -> None:
    assert str(HijriDate(1447, 6, 5)) == "1447/06/05"


@pytest.mark.parametrize(("month", "day"), [(0, 1), (13, 1), (6, 0), (6, 31)])
def test_hijri_date_rejects_impossible_fields(month: int, day: int) -> None:
    with pytest.raises(ValueError, match="Hijri"):
        HijriDate(1447, month, day)


# --- Conversion ---------------------------------------------------------------


def test_umm_al_qura_conversion_is_exact() -> None:
    result = to_gregorian(HijriDate(1447, 6, 15))
    assert result.is_exact
    assert result.earliest == date(2025, 12, 6)
    assert result.reasons == frozenset()


@pytest.mark.parametrize(
    ("hijri", "gregorian"),
    [
        (HijriDate(1447, 1, 1), date(2025, 6, 26)),
        (HijriDate(1447, 9, 1), date(2026, 2, 18)),
        (HijriDate(1447, 10, 1), date(2026, 3, 20)),
        (HijriDate(1445, 9, 1), date(2024, 3, 11)),
    ],
)
def test_known_month_starts(hijri: HijriDate, gregorian: date) -> None:
    assert to_gregorian(hijri).earliest == gregorian
    assert to_hijri(gregorian) == hijri


def test_month_lengths() -> None:
    assert hijri_month_length(1447, 6) == 29
    assert hijri_month_length(1447, 9) == 30


def test_day_29_and_next_month_day_1_are_consecutive() -> None:
    day_29 = to_gregorian(HijriDate(1447, 6, 29)).earliest
    next_first = to_gregorian(HijriDate(1447, 7, 1)).earliest
    assert next_first - day_29 == timedelta(days=1)


def test_day_30_of_29_day_month_is_a_two_day_range() -> None:
    result = to_gregorian(HijriDate(1447, 6, 30))
    assert not result.is_exact
    assert (result.earliest, result.latest) == (date(2025, 12, 20), date(2025, 12, 21))
    assert result.reasons == {Uncertainty.DAY_30_IN_29_DAY_MONTH}


def test_day_30_of_30_day_month_is_exact() -> None:
    assert to_gregorian(HijriDate(1447, 9, 30)).is_exact


def test_sighting_basis_widens_by_a_day_each_side() -> None:
    result = to_gregorian(HijriDate(1447, 10, 1), HijriBasis.SIGHTING)
    assert (result.earliest, result.latest) == (date(2026, 3, 19), date(2026, 3, 21))
    assert result.reasons == {Uncertainty.SIGHTING_BASIS}


def test_uncertainties_compound() -> None:
    result = to_gregorian(HijriDate(1447, 6, 30), HijriBasis.SIGHTING)
    assert (result.earliest, result.latest) == (date(2025, 12, 19), date(2025, 12, 22))
    assert result.reasons == {Uncertainty.SIGHTING_BASIS, Uncertainty.DAY_30_IN_29_DAY_MONTH}


def test_hijri_year_end_rolls_over() -> None:
    last = HijriDate(1447, 12, hijri_month_length(1447, 12))
    first = HijriDate(1448, 1, 1)
    assert to_gregorian(first).earliest - to_gregorian(last).earliest == timedelta(days=1)
    assert to_hijri(to_gregorian(last).earliest + timedelta(days=1)) == first


def test_round_trip_over_two_years() -> None:
    start = date(2025, 1, 1)
    for offset in range(730):
        day = start + timedelta(days=offset)
        assert to_gregorian(to_hijri(day)).earliest == day


def test_out_of_range_years_raise() -> None:
    with pytest.raises(HijriRangeError, match="1342"):
        to_gregorian(HijriDate(1342, 1, 1))
    with pytest.raises(HijriRangeError):
        hijri_month_length(1501, 1)
    with pytest.raises(HijriRangeError):
        to_hijri(date(1900, 1, 1))


# --- DateResolution -----------------------------------------------------------


def test_resolution_membership_and_validation() -> None:
    res = DateResolution(date(2025, 12, 20), date(2025, 12, 21))
    assert date(2025, 12, 21) in res
    assert date(2025, 12, 22) not in res
    assert "2025-12-20" not in res
    with pytest.raises(ValueError, match="before"):
        DateResolution(date(2025, 12, 21), date(2025, 12, 20))


# --- Deadlines ----------------------------------------------------------------


def test_readme_worked_example_fifteen_days_from_hijri_letter() -> None:
    # "...على أن يتم استكمال النواقص خلال ١٥ يوماً من تاريخه" on a letter dated ١٤٤٧/٠٦/١٥هـ
    issued = to_gregorian(parse_hijri("١٤٤٧/٠٦/١٥هـ"))
    deadline = add_days(issued, 15)
    assert deadline.is_exact
    assert deadline.act_by == date(2025, 12, 21)
    assert to_hijri(deadline.act_by) == HijriDate(1447, 7, 1)
    assert deadline.rule == "15 days"


def test_day_deadline_carries_uncertainty_through() -> None:
    issued = to_gregorian(HijriDate(1447, 6, 30))
    deadline = add_days(issued, 10)
    assert not deadline.is_exact
    assert deadline.act_by == date(2025, 12, 30)
    assert deadline.due.latest == date(2025, 12, 31)
    assert Uncertainty.DAY_30_IN_29_DAY_MONTH in deadline.due.reasons


def test_hijri_month_deadline_crosses_year() -> None:
    deadline = add_hijri_months(HijriDate(1447, 12, 10), 2)
    assert deadline.counted_in is Calendar.HIJRI
    assert deadline.is_exact
    assert to_hijri(deadline.act_by) == HijriDate(1448, 2, 10)
    assert deadline.rule == "2 Hijri months"


def test_hijri_month_deadline_clamps_and_flags() -> None:
    deadline = add_hijri_months(HijriDate(1447, 5, 30), 1)  # Jumada II has 29 days
    assert deadline.act_by == to_gregorian(HijriDate(1447, 6, 29)).earliest
    assert deadline.due.latest == deadline.act_by + timedelta(days=1)
    assert deadline.due.reasons == {Uncertainty.CLAMPED_TO_MONTH_END}
    assert deadline.rule == "1 Hijri month"


def test_hijri_month_deadline_on_sighting_basis() -> None:
    deadline = add_hijri_months(HijriDate(1447, 8, 15), 1, HijriBasis.SIGHTING)
    assert Uncertainty.SIGHTING_BASIS in deadline.issued.reasons
    assert (deadline.due.latest - deadline.due.earliest).days == 2


def test_gregorian_month_deadline_exact() -> None:
    deadline = add_gregorian_months(date(2025, 12, 15), 2)
    assert deadline.counted_in is Calendar.GREGORIAN
    assert deadline.act_by == date(2026, 2, 15)
    assert deadline.is_exact


@pytest.mark.parametrize(
    ("issued", "due_earliest", "due_latest"),
    [
        (date(2026, 1, 31), date(2026, 2, 28), date(2026, 3, 3)),
        (date(2028, 1, 31), date(2028, 2, 29), date(2028, 3, 2)),  # leap year
    ],
)
def test_gregorian_month_deadline_clamps(
    issued: date, due_earliest: date, due_latest: date
) -> None:
    deadline = add_gregorian_months(issued, 1)
    assert (deadline.due.earliest, deadline.due.latest) == (due_earliest, due_latest)
    assert deadline.due.reasons == {Uncertainty.CLAMPED_TO_MONTH_END}
    assert deadline.rule == "1 Gregorian month"


def test_gregorian_month_deadline_into_december() -> None:
    assert add_gregorian_months(date(2026, 11, 30), 1).act_by == date(2026, 12, 30)


# --- Parsing ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "١٤٤٧/٠٦/١٥هـ",
        "١٤٤٧/٠٦/١٥ هـ",
        "1447/06/15",
        "1447-6-15",
        "15/06/1447هـ",
        "١٥-٠٦-١٤٤٧ ه",
        "۱۴۴۷/۰۶/۱۵",
        "\u200f١٤٤٧/٠٦/١٥\u200fهـ",
        "1447 / 06 / 15 هـ.",
    ],
)
def test_parse_hijri_variants(text: str) -> None:
    assert parse_hijri(text) == HijriDate(1447, 6, 15)


@pytest.mark.parametrize("text", ["", "١٤٤٧/٠٦", "الخامس عشر من جمادى الآخرة", "06/15/47"])
def test_parse_hijri_rejects_non_dates(text: str) -> None:
    with pytest.raises(ValueError, match="not a Hijri date"):
        parse_hijri(text)


def test_parse_hijri_rejects_impossible_month() -> None:
    with pytest.raises(ValueError, match="month"):
        parse_hijri("1447/13/01")


def test_parse_hijri_rejects_long_input_quickly() -> None:
    with pytest.raises(ValueError, match="longer than"):
        parse_hijri("1" + " " * 100_000 + "x")


# --- parse_gregorian ----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("٢٠٢٥/١٢/٠٦م", date(2025, 12, 6)),
        ("06/12/2025م", date(2025, 12, 6)),
        ("2025-12-06", date(2025, 12, 6)),
        ("6 ديسمبر 2025م", date(2025, 12, 6)),
        ("\N{RIGHT-TO-LEFT MARK}١ أغسطس ٢٠٢٦ م", date(2026, 8, 1)),
    ],
)
def test_parse_gregorian(text: str, expected: date) -> None:
    assert parse_gregorian(text) == expected


@pytest.mark.parametrize("text", ["٢٠٢٥/١٣/٠١م", "6 بلوتو 2025", "ليس تاريخاً", "1" * 80])
def test_parse_gregorian_rejects(text: str) -> None:
    with pytest.raises(ValueError, match=r"(?i)not a gregorian date|month must be"):
        parse_gregorian(text)
