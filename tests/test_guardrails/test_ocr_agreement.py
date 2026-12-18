from muaqqib.guardrails.ocr_agreement import squash, support, unconfirmed_fields, voters

# Two readings of the same commercial registration line: Tesseract read a 2 as a 3.
TESSERACT = "رقم السجل التجاري: 2050250310\nالتاريخ: 1447/01/03هـ"
ENLARGED = "رقم السجل التجاري: 2050250210\nالتاريخ: 1447/01/03ه"
ARABIC = "رقم السجل التجاري: ٢٠٥٠٢٥٠٢١٠\nالتاريخ: ١٤٤٧/٠١/٠٣هـ"
ARABIC_ENLARGED = "رقم السجل التجاري: ٢٠٥٠٢٥٠٣١٠\nالتاريخ: ١٤٤٧/٠١/٠٣هـ"
# Tesseract on an Arabic-Indic page: the digits come out as Western noise.
TESSERACT_ON_INDIC = "رقم السجل التجاري: ‎+.8.10.71٠\nالتاريخ: 21/1/73 )اه"


def test_squash_keeps_letters_and_digits_only() -> None:
    assert squash("م ع/٣٥٧/٤٦") == "مع35746"
    assert squash("HR-2025-0042") == "hr20250042"
    assert squash("الإدارة") == squash("الادارة")


def test_support_counts_the_readings_that_hold_a_value() -> None:
    assert support("2050250210", [TESSERACT, ENLARGED, ARABIC]) == 2
    assert support("١٤٤٧/٠١/٠٣", [TESSERACT, ENLARGED, ARABIC]) == 3


def test_a_value_only_one_reading_holds_is_unconfirmed() -> None:
    check = unconfirmed_fields(
        {"identifiers": ["2050250310"], "dates": ["1447/01/03"]}, [TESSERACT, ENLARGED]
    )
    assert check.found
    assert check.fields == ("identifiers",)
    assert check.describe("identifiers") == ("OCR engines do not agree on identifiers: 2050250310")


def test_only_readings_of_the_same_digit_script_vote() -> None:
    readings = [TESSERACT_ON_INDIC, ARABIC, ARABIC_ENLARGED]
    assert voters("٢٠٥٠٢٥٠٢١٠", readings) == [ARABIC, ARABIC_ENLARGED]
    assert voters("الإدارة العامة", readings) == readings
    check = unconfirmed_fields({"identifiers": ["٢٠٥٠٢٥٠٢١٠"]}, readings)
    assert check.fields == ("identifiers",)
    agreed = unconfirmed_fields({"dates": ["١٤٤٧/٠١/٠٣"]}, readings)
    assert not agreed.found


def test_a_value_only_one_reading_can_read_needs_only_that_one() -> None:
    check = unconfirmed_fields({"identifiers": ["٢٠٥٠٢٥٠٢١٠"]}, [TESSERACT_ON_INDIC, ARABIC])
    assert not check.found
    missing = unconfirmed_fields({"identifiers": ["٢٠٥٠٢٥٠٩٩٩"]}, [TESSERACT_ON_INDIC, ARABIC])
    assert missing.fields == ("identifiers",)


def test_nothing_is_judged_without_two_readings_or_for_short_values() -> None:
    assert not unconfirmed_fields({"identifiers": ["2050250310"]}, [TESSERACT]).found
    assert not unconfirmed_fields({"identifiers": ["2050250310"]}, [TESSERACT, "  "]).found
    assert not unconfirmed_fields({"deadlines": ["(٥"]}, [TESSERACT, ENLARGED]).found
    assert voters("123", ["نص بلا أرقام", "نص آخر"]) == ["نص بلا أرقام", "نص آخر"]


def test_a_reference_is_judged_on_its_digits_and_a_short_count_on_its_words() -> None:
    # The merge took م from Tesseract and the digits from the Arabic models.
    readings = ["الرقم: م ع/٣٥٧/٤٦ خلال (١٥) يوماً", "الرقم: ح ع/٣٥٧/٤٦ خلال (١٥) يوماً"]
    assert support("م ع/٣٥٧/٤٦", readings) == 2
    assert support("خلال (١٥", readings) == 2
    assert support("خلال (١٦", readings) == 0
    assert support("م ع/٣٥٨/٤٦", readings) == 0


def test_a_value_with_ocr_garbage_symbols_is_unconfirmed_even_if_every_reading_has_it() -> None:
    readings = ["الرقم: </47/9160", "الرقم: </47/9160"]
    assert unconfirmed_fields({"reference_number": ["</47/9160"]}, readings).found
    assert not unconfirmed_fields(
        {"reference_number": ["HR-2025-0042"]}, ["HR-2025-0042"] * 2
    ).found
