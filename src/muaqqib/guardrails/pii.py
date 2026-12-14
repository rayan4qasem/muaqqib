"""Find and mask personal identity numbers before anything is logged or traced.

Saudi PDPL treats national ID and Iqama numbers, and personal bank accounts, as
personal data (README section 8). This module masks them in any string, or in any
nested structure of strings, keeping the last two characters so a person can still
tell two masked values apart.

Commercial Registration and VAT numbers identify businesses and are public, so they
are left alone. A 10-digit run starting with 1 or 2 is masked even when its checksum
fails: a mistyped ID is still somebody's ID.

Example:
    >>> redact("هوية رقم ١٠٩٣٨٤٧٢٦٥ والإقامة 2416720932")
    'هوية رقم [national_id …65] والإقامة [iqama …32]'
    >>> redact("IBAN SA88 8000 0123 4567 8901 2345, VAT 300123456700003")
    'IBAN [iban …45], VAT 300123456700003'
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

from muaqqib.arabic.normalize import to_western_digits

_DIGIT: Final = r"[0-9\u0660-\u0669\u06f0-\u06f9]"
_PERSON_ID: Final = re.compile(
    rf"(?<!{_DIGIT})([12\u0661\u0662\u06f1\u06f2]{_DIGIT}{{9}})(?!{_DIGIT})"
)
_IBAN: Final = re.compile(rf"\bSA\s?{_DIGIT}{{2}}(?:\s?[0-9A-Z]|{_DIGIT}){{20}}", re.I)
_KINDS: Final = {"1": "national_id", "2": "iqama"}


def _mask(kind: str, value: str) -> str:
    tail = to_western_digits(value.replace(" ", ""))[-2:]
    return f"[{kind} …{tail}]"


def redact(text: str) -> str:
    """Mask national ID, Iqama and IBAN numbers in ``text``."""
    text = _IBAN.sub(lambda m: _mask("iban", m.group(0)), text)
    return _PERSON_ID.sub(
        lambda m: _mask(_KINDS[to_western_digits(m.group(1)[0])], m.group(1)), text
    )


def contains_pii(text: str) -> bool:
    """True if ``text`` holds anything :func:`redact` would mask."""
    return redact(text) != text


def redact_data(value: Any) -> Any:
    """Redact every string inside nested dicts, lists and tuples; keep other values."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, Mapping):
        return {key: redact_data(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        return [redact_data(item) for item in value]
    return value
