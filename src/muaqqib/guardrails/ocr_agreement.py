r"""Send a scan to a person when the OCR engines do not agree on a key value.

Fused OCR is right far more often than either engine alone, but where the engines
disagree on a digit the merge has to pick one, and a picked digit can still pass
every format check: a commercial registration or VAT number has no checksum, and
a reference number or a date has none at all. On the synthetic benchmark these
were most of the documents that passed without review while a key value was wrong.

This module is the model-free cross-check. Every value an action could depend on
(the reference number, the dates, the counted deadline, every identifier without a
checksum) is looked up in each engine's own reading of the page. A value that too
few readings contain is reported as unconfirmed, and validation sends the document
to a person. So is a value holding a symbol no such value is written with (``<``,
``$``, ``¢``): OCR puts those where it could not read a letter.

Only readings that can read the value's digits get a vote. Tesseract turns
Arabic-Indic digits into Western noise and the Arabic models do the reverse, so a
reading votes on a value written in one digit script only if it holds at least half
as many long numbers in that script as the reading with the most. A value that only
one reading can read is required in that one: there is nothing to compare it with.

Matching ignores everything but letters and digits after normalization, so spacing,
separators, hamza forms and Arabic-Indic or Western digits do not matter.

Example:
    >>> readings = ["السجل التجاري: 2050250210", "السجل التجاري: 2050250310"]
    >>> unconfirmed_fields({"identifiers": ["2050250210"]}, readings).fields
    ('identifiers',)
    >>> readings = ["الرقم: م ع/٣٥٧/٤٦", "الرقم: مع /357/46"]
    >>> unconfirmed_fields({"reference_number": ["م ع/٣٥٧/٤٦"]}, readings).fields
    ()
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from muaqqib.arabic.normalize import normalize_for_matching

MIN_SUPPORT: Final = 2
"""How many independent readings must contain a value for it to count as confirmed."""
MIN_VALUE_CHARS: Final = 4
"""Shorter values (a lone day number) match by chance; they are not judged."""
_NOT_ALNUM: Final = re.compile(r"[^0-9a-z\u0621-\u064a]")
_ARABIC_LETTERS: Final = re.compile(r"[\u0621-\u064a]")
# Symbols no reference, date or identifier is written with; OCR puts them where it
# could not read a letter (``</47/9160`` for ``ت/47/9160``).
_GARBLE: Final = re.compile(r"[<>$¢£€§©®°±|\\^~?؟+&%*@#«»“”\"]")
_SCRIPTS: Final = {
    "indic": (re.compile(r"[٠-٩۰-۹]"), re.compile(r"[٠-٩۰-۹]{4,}")),
    "western": (re.compile(r"[0-9]"), re.compile(r"[0-9]{4,}")),
}


def squash(text: str) -> str:
    """Letters and digits only, normalized for matching and lower-cased.

    Example:
        >>> squash("م ع/٣٥٧/٤٦")
        'مع35746'
    """
    return _NOT_ALNUM.sub("", normalize_for_matching(text).casefold())


@dataclass(frozen=True, slots=True)
class AgreementCheck:
    """Key fields with a value that too few OCR readings confirm."""

    fields: tuple[str, ...]
    values: tuple[str, ...]

    @property
    def found(self) -> bool:
        """True if at least one value is unconfirmed."""
        return bool(self.fields)

    def describe(self, field: str) -> str:
        """A one-line reason for the review queue."""
        shown = ", ".join(v for f, v in zip(self.fields, self.values, strict=True) if f == field)
        return f"OCR engines do not agree on {field}: {shown}"


def _numeric(text: str) -> str:
    """Digits and Latin letters only: the part of a value the digit readers vote on."""
    return _ARABIC_LETTERS.sub("", squash(text))


def support(value: str, readings: Sequence[str]) -> int:
    """How many of ``readings`` contain ``value`` once both are squashed.

    A value with at least :data:`MIN_VALUE_CHARS` digits and Latin letters is
    compared on those alone. The merge takes the Arabic letters of a reference such
    as ``م ع/٣٥٧/٤٦`` from one engine and its Arabic-Indic digits from the other, so
    no single reading holds the whole; the letters have their own check
    (:func:`muaqqib.ingest.arabic_ocr.reference_disagreement`). A short number keeps
    its words (``خلال (١٥``), or it would match any longer number.
    """
    needle = _numeric(value)
    if len(needle) >= MIN_VALUE_CHARS:
        return sum(needle in _numeric(reading) for reading in readings)
    needle = squash(value)
    return sum(needle in squash(reading) for reading in readings)


def _script(value: str) -> str | None:
    """The digit script ``value`` is written in, or ``None`` if it has no digits."""
    for name, (digit, _) in _SCRIPTS.items():
        if digit.search(value):
            return name
    return None


def voters(value: str, readings: Sequence[str]) -> list[str]:
    """The readings that can read ``value``'s digits (all of them if it has none)."""
    script = _script(value)
    if script is None:
        return list(readings)
    long_number = _SCRIPTS[script][1]
    counts = [len(long_number.findall(reading)) for reading in readings]
    best = max(counts, default=0)
    if best == 0:
        return list(readings)
    return [r for r, n in zip(readings, counts, strict=True) if 2 * n >= best]


def unconfirmed_fields(
    values: Mapping[str, Sequence[str]],
    readings: Sequence[str],
    min_support: int = MIN_SUPPORT,
) -> AgreementCheck:
    """Report the values in ``values`` (field name to raw values) that too few readings hold.

    With fewer readings than ``min_support`` (plain text, a single engine) nothing can
    be cross-checked and nothing is reported.
    """
    pages = [r for r in readings if r.strip()]
    if len(pages) < min_support:
        return AgreementCheck((), ())
    fields: list[str] = []
    found: list[str] = []
    for field, raws in values.items():
        for raw in raws:
            if len(squash(raw)) < MIN_VALUE_CHARS:
                continue
            eligible = voters(raw, pages)
            garbled = _GARBLE.search(raw) is not None
            if garbled or support(raw, eligible) < min(min_support, len(eligible)):
                fields.append(field)
                found.append(raw.strip())
    return AgreementCheck(tuple(fields), tuple(found))
