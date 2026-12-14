"""All identifiers here are fabricated. None belongs to a real person or business."""

import pytest

from muaqqib.arabic.identifiers import (
    Failure,
    IdentifierKind,
    clean,
    iban_mod97,
    identify,
    is_unified_number,
    luhn_check_digit,
    luhn_valid,
    validate_commercial_registration,
    validate_iban,
    validate_iqama,
    validate_national_id,
    validate_vat,
)

FAKE_NATIONAL_ID = "1234567897"
FAKE_IQAMA = "2345678904"
FAKE_IBAN = "SA0380000000608010167519"  # the SAMA/registry example, not a real account

# --- National ID and Iqama ----------------------------------------------------


@pytest.mark.parametrize("raw", [FAKE_NATIONAL_ID, "1000000008", "١٢٣٤٥٦٧٨٩٧", "1234 567 897"])
def test_valid_national_ids(raw: str) -> None:
    result = validate_national_id(raw)
    assert result.is_valid
    assert result.checksum_verified
    assert result.kind is IdentifierKind.NATIONAL_ID


def test_national_id_value_is_cleaned() -> None:
    assert validate_national_id("١٢٣٤-٥٦٧-٨٩٧").value == FAKE_NATIONAL_ID


@pytest.mark.parametrize("position", range(10))
def test_any_single_wrong_digit_fails_checksum(position: int) -> None:
    digits = list(FAKE_NATIONAL_ID)
    digits[position] = str((int(digits[position]) + 1) % 10)
    result = validate_national_id("".join(digits))
    expected = Failure.WRONG_PREFIX if position == 0 else Failure.BAD_CHECKSUM
    assert result.failure is expected
    assert not result.is_valid


def test_adjacent_transposition_fails_checksum() -> None:
    assert validate_national_id("1243567897").failure is Failure.BAD_CHECKSUM


@pytest.mark.parametrize(
    ("raw", "failure"),
    [
        ("123456789", Failure.WRONG_LENGTH),
        ("12345678970", Failure.WRONG_LENGTH),
        ("", Failure.WRONG_LENGTH),
        ("12345678O7", Failure.NOT_DIGITS),  # OCR read a zero as the letter O
        (FAKE_IQAMA, Failure.WRONG_PREFIX),
    ],
)
def test_invalid_national_ids(raw: str, failure: Failure) -> None:
    assert validate_national_id(raw).failure is failure


def test_iqama() -> None:
    assert validate_iqama(FAKE_IQAMA).is_valid
    assert validate_iqama("٢٨٧٦٥٤٣٢١٢").is_valid
    assert validate_iqama(FAKE_NATIONAL_ID).failure is Failure.WRONG_PREFIX
    assert validate_iqama("2345678905").failure is Failure.BAD_CHECKSUM


def test_luhn_helpers() -> None:
    assert luhn_check_digit("123456789") == "7"
    assert luhn_valid("79927398713")  # the textbook Luhn example
    assert not luhn_valid("79927398710")
    assert not luhn_valid("١٢٣")
    with pytest.raises(ValueError, match="ASCII digits"):
        luhn_check_digit("12a")


@pytest.mark.parametrize("body", ["10000000", "99999999", "31415926", "27182818"])
def test_generated_fake_ids_validate(body: str) -> None:
    for prefix, validate in (("1", validate_national_id), ("2", validate_iqama)):
        stem = prefix + body
        assert validate(stem + luhn_check_digit(stem)).is_valid


# --- Commercial Registration --------------------------------------------------


@pytest.mark.parametrize("raw", ["1010123456", "4030987654", "7001234567", "٤٠٣٠٩٨٧٦٥٤"])
def test_commercial_registration_format(raw: str) -> None:
    result = validate_commercial_registration(raw)
    assert result.is_valid
    assert not result.checksum_verified  # no public check digit exists


@pytest.mark.parametrize(
    ("raw", "failure"),
    [("101012345", Failure.WRONG_LENGTH), ("10101234X6", Failure.NOT_DIGITS)],
)
def test_invalid_commercial_registration(raw: str, failure: Failure) -> None:
    assert validate_commercial_registration(raw).failure is failure


def test_unified_number() -> None:
    assert is_unified_number("7001234567")
    assert not is_unified_number("1010123456")
    assert not is_unified_number("700123")


# --- VAT ----------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["300000000000003", "310123456700003", "٣١٠١٢٣٤٥٦٧٠٠٠٠٣"])
def test_valid_vat(raw: str) -> None:
    result = validate_vat(raw)
    assert result.is_valid
    assert not result.checksum_verified


@pytest.mark.parametrize(
    ("raw", "failure"),
    [
        ("31012345670000", Failure.WRONG_LENGTH),
        ("210123456700003", Failure.WRONG_PREFIX),
        ("310123456700001", Failure.WRONG_SUFFIX),
        ("3101234567OOOO3", Failure.NOT_DIGITS),
    ],
)
def test_invalid_vat(raw: str, failure: Failure) -> None:
    assert validate_vat(raw).failure is failure


# --- IBAN ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        FAKE_IBAN,
        "SA03 8000 0000 6080 1016 7519",
        "sa0380000000608010167519",
        "SA03 ٨٠٠٠ 0000 6080 1016 7519",
    ],
)
def test_valid_iban(raw: str) -> None:
    result = validate_iban(raw)
    assert result.is_valid
    assert result.checksum_verified
    assert result.value == FAKE_IBAN


@pytest.mark.parametrize(
    ("raw", "failure"),
    [
        ("SA038000000060801016751", Failure.WRONG_LENGTH),
        ("AE0380000000608010167519", Failure.WRONG_PREFIX),
        ("SA0380000000608010167518", Failure.BAD_CHECKSUM),  # last digit misread
        ("SA0480000000608010167519", Failure.BAD_CHECKSUM),  # check digits wrong
        ("SAX380000000608010167519", Failure.NOT_DIGITS),
        ("SA038000000060801016751!", Failure.NOT_DIGITS),
    ],
)
def test_invalid_iban(raw: str, failure: Failure) -> None:
    assert validate_iban(raw).failure is failure


def test_iban_mod97() -> None:
    assert iban_mod97(FAKE_IBAN) == 1
    assert iban_mod97("GB82WEST12345698765432") == 1  # the ISO 13616 example


# --- identify -----------------------------------------------------------------


def test_identify_unambiguous() -> None:
    kinds = [r.kind for r in identify(FAKE_IQAMA)]
    assert kinds == [IdentifierKind.IQAMA, IdentifierKind.COMMERCIAL_REGISTRATION]
    assert [r.kind for r in identify("310123456700003")] == [IdentifierKind.VAT]
    assert [r.kind for r in identify(FAKE_IBAN)] == [IdentifierKind.IBAN]


def test_identify_surfaces_ambiguity() -> None:
    kinds = {r.kind for r in identify(FAKE_NATIONAL_ID)}
    assert kinds == {IdentifierKind.NATIONAL_ID, IdentifierKind.COMMERCIAL_REGISTRATION}


def test_identify_nothing() -> None:
    assert identify("REF-2024/117") == ()


def test_clean() -> None:
    assert clean(" sa03-٨٠٠٠\u00a00000 ") == "SA0380000000"
