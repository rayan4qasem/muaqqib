"""Saudi identifier validation (README section 5.5).

Validation turns extraction into a guardrail: an identifier that fails its checksum
means OCR or the model misread a digit, and the system should say so.

What can be checked differs by identifier, and this module does not pretend otherwise:

======================  =========================================  ===============
Identifier              Format                                     Check
======================  =========================================  ===============
National ID (الهوية)     10 digits, starts with 1                   Luhn
Iqama (الإقامة)          10 digits, starts with 2                   Luhn
Commercial Registration 10 digits; unified number starts with 7    format only
VAT (الرقم الضريبي)      15 digits, starts and ends with 3          format only
IBAN                    ``SA`` + 2 check + 2 bank digits + 18      ISO 13616 mod-97
======================  =========================================  ===============

CR and VAT numbers have no publicly documented check digit, so only their format is
validated. Since the 2025 Commercial Registration Law, establishments carry a unified
national number starting with 7 alongside legacy CR numbers; both are accepted.

All validators accept Arabic-Indic digits and ignore spaces and hyphens.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from muaqqib.arabic.normalize import to_western_digits


class IdentifierKind(StrEnum):
    """The type of Saudi identifier."""

    NATIONAL_ID = "national_id"
    IQAMA = "iqama"
    COMMERCIAL_REGISTRATION = "commercial_registration"
    VAT = "vat"
    IBAN = "iban"


class Failure(StrEnum):
    """Why an identifier was rejected."""

    WRONG_LENGTH = "wrong_length"
    NOT_DIGITS = "not_digits"
    """Characters that cannot appear in this identifier."""
    WRONG_PREFIX = "wrong_prefix"
    WRONG_SUFFIX = "wrong_suffix"
    BAD_CHECKSUM = "bad_checksum"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """The outcome of validating one identifier.

    ``value`` is the cleaned form (Western digits, no separators, upper case) so that
    callers can store a canonical value even when the input came from OCR.
    """

    kind: IdentifierKind
    value: str
    failure: Failure | None = None
    checksum_verified: bool = False

    @property
    def is_valid(self) -> bool:
        """True when the identifier passed every available check."""
        return self.failure is None


_SEPARATORS: Final = re.compile(r"[\s\-]+")  # \s also matches no-break space


def clean(raw: str) -> str:
    """Return ``raw`` with Western digits, no spaces or hyphens, in upper case."""
    return _SEPARATORS.sub("", to_western_digits(raw)).upper()


# --- Checksums ----------------------------------------------------------------


def luhn_check_digit(body: str) -> str:
    """Return the digit that makes ``body + digit`` pass the Luhn check.

    Useful for generating realistic but fake National ID and Iqama numbers for
    test data (README section 7.1): ``"1" + eight digits`` plus this digit.
    """
    if not body.isascii() or not body.isdigit():
        msg = f"Luhn body must be ASCII digits, got {body!r}"
        raise ValueError(msg)
    total = _luhn_sum(body + "0")
    return str((10 - total % 10) % 10)


def _luhn_sum(digits: str) -> int:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            value = value - 9 if value > 9 else value
        total += value
    return total


def luhn_valid(digits: str) -> bool:
    """Return True if an ASCII digit string passes the Luhn checksum."""
    return digits.isascii() and digits.isdigit() and _luhn_sum(digits) % 10 == 0


def iban_mod97(iban: str) -> int:
    """Return the ISO 13616 / ISO 7064 mod-97 remainder (1 means valid)."""
    rearranged = iban[4:] + iban[:4]
    return int("".join(str(int(char, 36)) for char in rearranged)) % 97


# --- Validators ---------------------------------------------------------------


def _digits_check(
    kind: IdentifierKind, value: str, length: int, prefixes: str
) -> ValidationResult | None:
    """Shared length/digit/prefix checks. Returns a failure, or None if all pass."""
    if len(value) != length:
        return ValidationResult(kind, value, Failure.WRONG_LENGTH)
    if not (value.isascii() and value.isdigit()):
        return ValidationResult(kind, value, Failure.NOT_DIGITS)
    if prefixes and value[0] not in prefixes:
        return ValidationResult(kind, value, Failure.WRONG_PREFIX)
    return None


def _luhn_identifier(raw: str, kind: IdentifierKind, prefix: str) -> ValidationResult:
    value = clean(raw)
    if (failed := _digits_check(kind, value, 10, prefix)) is not None:
        return failed
    if not luhn_valid(value):
        return ValidationResult(kind, value, Failure.BAD_CHECKSUM)
    return ValidationResult(kind, value, checksum_verified=True)


def validate_national_id(raw: str) -> ValidationResult:
    """Validate a Saudi National ID: 10 digits, starts with 1, Luhn checksum."""
    return _luhn_identifier(raw, IdentifierKind.NATIONAL_ID, "1")


def validate_iqama(raw: str) -> ValidationResult:
    """Validate an Iqama (resident ID): 10 digits, starts with 2, Luhn checksum."""
    return _luhn_identifier(raw, IdentifierKind.IQAMA, "2")


def validate_commercial_registration(raw: str) -> ValidationResult:
    """Validate a CR or unified establishment number: 10 digits (format only)."""
    value = clean(raw)
    kind = IdentifierKind.COMMERCIAL_REGISTRATION
    failed = _digits_check(kind, value, 10, "")
    return failed if failed is not None else ValidationResult(kind, value)


def is_unified_number(raw: str) -> bool:
    """True for the unified national number (starts with 7) introduced in 2025."""
    result = validate_commercial_registration(raw)
    return result.is_valid and result.value.startswith("7")


def validate_vat(raw: str) -> ValidationResult:
    """Validate a VAT registration number: 15 digits, first and last digit 3."""
    value = clean(raw)
    kind = IdentifierKind.VAT
    if (failed := _digits_check(kind, value, 15, "3")) is not None:
        return failed
    if not value.endswith("3"):
        return ValidationResult(kind, value, Failure.WRONG_SUFFIX)
    return ValidationResult(kind, value)


def validate_iban(raw: str) -> ValidationResult:
    """Validate a Saudi IBAN with the ISO 13616 mod-97 check.

    Layout (SWIFT IBAN registry): ``SA``, 2 check digits, a 2-digit bank code and an
    18-character alphanumeric account number; 24 characters in total.
    """
    value = clean(raw)
    kind = IdentifierKind.IBAN
    if len(value) != 24:
        return ValidationResult(kind, value, Failure.WRONG_LENGTH)
    if not value.startswith("SA"):
        return ValidationResult(kind, value, Failure.WRONG_PREFIX)
    if not (value[2:6].isdigit() and value.isascii() and value.isalnum()):
        return ValidationResult(kind, value, Failure.NOT_DIGITS)
    if iban_mod97(value) != 1:
        return ValidationResult(kind, value, Failure.BAD_CHECKSUM)
    return ValidationResult(kind, value, checksum_verified=True)


def identify(raw: str) -> tuple[ValidationResult, ...]:
    """Return every identifier type ``raw`` is a valid instance of.

    The answer can hold more than one result: a legacy CR such as ``1010123456`` has
    the same shape as a National ID, and only context can decide between them.
    """
    validators = (
        validate_national_id,
        validate_iqama,
        validate_commercial_registration,
        validate_vat,
        validate_iban,
    )
    return tuple(result for validate in validators if (result := validate(raw)).is_valid)
