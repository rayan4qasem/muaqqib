"""OCR repairs from extra Tesseract readings.

Every engine line here is real output on the synthetic scans: Tesseract with
``ara+eng`` (the default), ``eng`` only, ``ara`` only, ``ara+eng`` on a copy enlarged
to 1600 px, and mawshor's Arabic models. All identifiers are synthetic.
"""

import pytest

from muaqqib.arabic.identifiers import validate_iban
from muaqqib.ingest.arabic_ocr import Readings, fuse_readings
from muaqqib.ingest.ocr_repair import (
    align_lines,
    iban_candidates,
    repair_ibans,
    restore_arabic_letters,
    restore_latin_identifiers,
    restore_reference_prefix,
    restore_split_dates,
    vote_second_reading,
)

# ntf-011, light scan: Tesseract reverses the grouped IBAN, English reads it in order.
TESS_REVERSED = "طريق التحويل إلى الحساب رقم 6569 2654 3259 9058 1009 -SA24"
ENGLISH_GROUPED = "-SA24 1009 9058 3259 2654 6569 8) sLusd II Jogautl Soy"
MAW_GARBLED = "طريق التحويل إلي الحساب رقم و٥ك٥ +كه٦ وكحك &ك٥و و٦٥٥ ٨٤٨$."
IBAN_011 = "SA2410099058325926546569"


def test_english_reading_restores_a_latin_reference() -> None:
    english = "HR-2025-9593 :03,II"
    assert restore_latin_identifiers("الرقم: 18-2025-9593", english) == "الرقم: HR-2025-9593"


def test_english_reading_never_replaces_a_date() -> None:
    # A Western date is similar to the English reading's date, but it carries no
    # capital letters, so it is no identifier and stays as the merge read it.
    text = "التاريخ: 1447/10/27هـ"
    assert restore_latin_identifiers(text, "1447/10/21 :ezlil") == text


def test_dissimilar_tokens_are_left_alone() -> None:
    assert restore_latin_identifiers("الرقم: 4030560945", "HR-2025-9593") == "الرقم: 4030560945"


def test_iban_candidates_try_both_orders() -> None:
    assert iban_candidates(TESS_REVERSED) == [IBAN_011]
    assert iban_candidates(ENGLISH_GROUPED) == [IBAN_011]


def test_iban_candidates_read_a_dollar_sign_as_s() -> None:
    assert iban_candidates("رقم الآيبان: $A4645749748027158012469") == ["SA4645749748027158012469"]


def test_iban_candidates_reject_a_failed_checksum() -> None:
    # One digit off: mod-97 fails, so this is never offered as a repair.
    assert not validate_iban("SA4645749748027158012468").is_valid
    assert iban_candidates("رقم الآيبان: SA4645749748027158012468") == []


def test_garbled_iban_is_replaced_in_groups_of_four() -> None:
    repaired = repair_ibans(MAW_GARBLED, [ENGLISH_GROUPED, TESS_REVERSED])
    assert repaired == "طريق التحويل إلي الحساب رقم SA24 1009 9058 3259 2654 6569."


def test_ungrouped_iban_is_written_whole() -> None:
    line = "رقم الآيبان: ووديهيرو؛«ت»ددد×ج٨حه"
    english = "$A2720695892628157368353 31.9! i,"
    assert repair_ibans(line, [english]) == "رقم الآيبان: SA2720695892628157368353"


def test_iban_already_present_is_untouched() -> None:
    text = "رقم الآيبان: SA2720695892628157368353"
    assert repair_ibans(text, ["$A2720695892628157368353"]) == text


def test_no_valid_iban_means_no_change() -> None:
    # English misread the check digits (SABE): nothing validates, nothing is written.
    text = "طريق التحويل إلى الحساب رقمم هو١هـ ٥٩٥$ و&ذ٦ ٥&و٦ ٨٥٤$، ٤٥١٤"
    assert repair_ibans(text, ["“SABE 2015 1980 7389 80406196 5) Lisi!"]) == text


def test_arabic_only_reading_restores_a_letter_read_as_a_symbol() -> None:
    assert restore_arabic_letters("الرقم: م ¢/2554/46", "الرقم: م ع/2554/46") == (
        "الرقم: م ع/2554/46"
    )


def test_arabic_only_reading_does_not_touch_digits() -> None:
    text = "الرقم: م ع/٣٥٧/٤٦"
    assert restore_arabic_letters(text, "الرقم: م ع/01//63") == text


def test_reference_prefix_comes_back_from_tesseract() -> None:
    readings = ["الرقم: م ع/01//63", "الرقم: م ع/47/لاه؟"]
    assert restore_reference_prefix("الرقم: ٣ ع/٣٥٧/٤٦", readings) == "الرقم: م ع/٣٥٧/٤٦"


def test_reference_prefix_left_alone_without_a_slip() -> None:
    text = "الرقم: م ع/٣٥٧/٤٦"
    assert restore_reference_prefix(text, ["الرقم: ح ع/٣٥٧/٤٦"]) == text


def test_reference_prefix_needs_a_reading_with_letters() -> None:
    text = "الرقم: ٣ ع/٣٥٧/٤٦"
    assert restore_reference_prefix(text, ["الرقم: م YoveVe"]) == text


def test_second_reading_wins_only_where_the_arabic_models_agree() -> None:
    # ntf-003, heavy scan: the enlarged copy reads المالي where the page read العالي.
    first = "نفيدكم بأن المقابل العالي المستحق"
    second = "نفيدكم بأن المقابل المالي المستحق"
    arabic = "نفيدكم بان المقابل المالي المستحق"
    assert vote_second_reading(first, second, arabic) == second


def test_second_reading_without_support_changes_nothing() -> None:
    first = "مؤسسة غيث للنقل"
    assert vote_second_reading(first, "مؤسسة غيث للتقل", "مؤسسة غيث لنقل") == first


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (["أ", "ب"], ["أ", "ب"], [("أ", "أ"), ("ب", "ب")]),
        (["المملكة العربية السعودية"], [], [("المملكة العربية السعودية", None)]),
        ([], ["الرقم: ٤٧"], [(None, "الرقم: ٤٧")]),
    ],
)
def test_align_lines_edges(
    first: list[str], second: list[str], expected: list[tuple[str | None, str | None]]
) -> None:
    assert align_lines(first, second) == expected


def test_all_readings_together_fix_reference_and_iban() -> None:
    readings = Readings(
        tesseract="الرقم: 18-2025-9593\n" + TESS_REVERSED,
        arabic="الرقم: ووكو-؟٥٠٠-٩٩\n" + MAW_GARBLED,
        english="HR-2025-9593 :03,II\n" + ENGLISH_GROUPED,
    )
    assert fuse_readings(readings).splitlines() == [
        "الرقم: HR-2025-9593",
        "طريق التحويل إلى الحساب رقم SA24 1009 9058 3259 2654 6569",
    ]


def test_helper_with_another_page_count_is_ignored() -> None:
    tesseract, arabic = "الرقم: 18-2025-9593", "الرقم: ووكو-؟٥٠٠-٩٩"
    two_pages = "HR-2025-9593\n\f\nHR-2025-9593"
    assert fuse_readings(Readings(tesseract, arabic, english=two_pages)) == fuse_readings(
        Readings(tesseract, arabic)
    )


def test_words_without_digits_are_not_identifiers() -> None:
    text = "شركة Al-Rajhi للتمويل"
    assert restore_latin_identifiers(text, "AL-RAJHI-2025") == text


def test_lines_only_one_reading_has_are_kept_or_dropped() -> None:
    # A line the second reading missed stays; a line only the second has is not added.
    first = "المملكة العربية السعودية\nوكيل الإدارة"
    assert vote_second_reading(first, "وكيل الإدارة\nعبدالله بن سعد العتيبي", "") == first
    letters = restore_arabic_letters(first, "عبدالله بن سعد العتيبي")
    assert letters == first


def test_reference_line_without_a_reference_shape_is_skipped() -> None:
    text = "رقم الهوية الوطنية: ١٨٥٦٢٦٠١٢٨\nالرقم: ٣ ع/٣٥٧/٤٦"
    assert restore_reference_prefix(text, ["الإدارة العامة\nالرقم: م ع/47/لاه؟"]) == (
        "رقم الهوية الوطنية: ١٨٥٦٢٦٠١٢٨\nالرقم: م ع/٣٥٧/٤٦"
    )


# The fine-tuned recognizer on dates the detector cut in two (dev req-019, test ntf-007).
@pytest.mark.parametrize(
    ("fine_tuned", "readings", "fixed"),
    [
        ("الموافق: 1/13 2025/1م", ["الموافق: 2025/11/13م"], "الموافق: 2025/11/13م"),
        (
            "ونأمل سداده في موعد أقصاه TI 1/09 1447/1هـ",
            ["ونأمل سداده في sega أقصاد 1447/11/09ه"],
            "ونأمل سداده في موعد أقصاه TI 1447/11/09هـ",
        ),
        # Arabic-Indic digits: the original models' reading of the enlarged page has it
        # whole; the date keeps the fine-tuned reading's digit script and suffix
        (
            "التاريخ: ٢/١٢ ١٤٤٧/١هـ",
            ["التاريخ: ‎-BIEAW/", "التاريخ: ١٤٤٧/١٢/١٢ه"],
            "التاريخ: ١٤٤٧/١٢/١٢هـ",
        ),
        # no suffix on the fine-tuned halves: the other reading's is used
        ("بتاريخ 1/13 1447/1 ونأمل", ["بتاريخ 1447/11/13ه. ونأمل"], "بتاريخ 1447/11/13هـ ونأمل"),
    ],
)
def test_split_dates_are_rebuilt_from_a_reading_with_the_same_digits(
    fine_tuned: str, readings: list[str], fixed: str
) -> None:
    assert restore_split_dates(fine_tuned, readings) == fixed


@pytest.mark.parametrize(
    ("fine_tuned", "readings"),
    [
        # one digit differs: the repair may reorder digits, never change them
        ("الموافق: 1/13 2025/1م", ["الموافق: 2025/11/18م"]),
        # the date is already whole
        ("الموافق: 2025/11/13م", ["الموافق: 2025/11/31م"]),
        # no reading has a whole date
        ("الموافق: 1/13 2025/1م", ["الموافق: 18/(١/:8 0م", ""]),
        # the digits are spread over words that are not one date
        ("رقم 2025 بتاريخ 1/13 لعام 1", ["رقم بتاريخ 2025/11/13م"]),
    ],
)
def test_dates_stay_unless_a_reading_holds_the_same_digits(
    fine_tuned: str, readings: list[str]
) -> None:
    assert restore_split_dates(fine_tuned, readings) == fine_tuned
