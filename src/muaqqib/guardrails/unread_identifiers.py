r"""Find identifier fields whose value was there but could not be read (README 5.5, 5.7).

A checksum catches an identifier with one misread digit. It cannot catch one that
OCR garbled beyond recognition: a ``رقم الآيبان`` line that came out as
``٩٥٤٤٩٩٥٩و$٩٩٨٨٩وكهما`` yields no identifier at all, so nothing fails, nothing is
flagged and the document looks complete. On the scanned evals this was the most
common way a wrong document passed without review.

This module is a model-free check that runs on every document, whichever extractor
or OCR engine read it. A line that names an identifier field (national ID, iqama,
commercial registration, VAT number, IBAN) and carries a long run of digits after
the label must be matched by an identifier the extractor returned. If none of the
extracted values occurs in that line, the value is reported as unread.

A label with no digits after it (``صورة الهوية الوطنية``, ``شهادة التسجيل
الضريبي``) is prose, not a field, and is never judged.

Matching runs on normalized text, so hamza forms, ة/ه spellings, Arabic-Indic or
Persian digits and spacing inside a number do not matter.

Example:
    >>> scan_for_unread_identifiers("رقم الآيبان: ٩٥٤٤٩٩و$٩٩٨٨٩وكهما", []).unread
    ('iban',)
    >>> scan_for_unread_identifiers("رقم الهوية الوطنية: ١٥٠٩٧٧١٠٩١", ["1509771091"]).unread
    ()
    >>> scan_for_unread_identifiers("مرفق صورة الهوية الوطنية", []).unread
    ()
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from muaqqib.arabic.normalize import normalize_for_matching

# Patterns run on MATCHING-normalized text: أ/إ/آ → ا, ة → ه, ى → ي, Western digits.
_LABELS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("iban", re.compile(r"ا?يبان|\biban\b", re.I)),
    ("vat", re.compile(r"ضريبي|\bvat\b", re.I)),
    ("commercial_registration", re.compile(r"السجل\s+التجاري|سجل\s+تجاري")),
    ("national_id", re.compile(r"الهويه|هويه\s+وطنيه|السجل\s+المدني")),
    ("iqama", re.compile(r"الاقامه|رقم\s+اقامه")),
)
# The shortest Saudi identifier (national ID, iqama, CR) has 10 digits. A field that
# kept fewer than this after the label is unlikely to be a number someone typed in.
MIN_VALUE_DIGITS: Final = 6
_NOT_ALNUM: Final = re.compile(r"[^0-9a-z]")


@dataclass(frozen=True, slots=True)
class UnreadScan:
    """Identifier fields present in the text whose value matched no extracted identifier."""

    unread: tuple[str, ...]
    lines: tuple[str, ...]

    @property
    def found(self) -> bool:
        """True if at least one identifier field was left unread."""
        return bool(self.unread)

    def describe(self) -> str:
        """A one-line reason for the review queue."""
        kinds = ", ".join(self.unread)
        return f"identifier field present but its value could not be read: {kinds}"


def _squash(text: str) -> str:
    """Lower-case letters and digits only, so spacing and separators do not matter."""
    return _NOT_ALNUM.sub("", normalize_for_matching(text).casefold())


def scan_for_unread_identifiers(text: str, extracted: Iterable[str]) -> UnreadScan:
    """Report identifier fields in ``text`` that none of the ``extracted`` values matches.

    Args:
        text: The source text the extractor read (OCR output for a scan).
        extracted: The raw identifier values the extractor returned, valid or not.
    """
    values = [v for v in (_squash(raw) for raw in extracted) if v]
    unread: list[str] = []
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = normalize_for_matching(raw_line)
        for kind, label in _LABELS:
            match = label.search(line)
            if match is None:
                continue
            after = line[match.end() :]
            if sum(ch.isdigit() for ch in after) < MIN_VALUE_DIGITS:
                continue
            squashed = _squash(after)
            if not any(value in squashed for value in values):
                unread.append(kind)
                lines.append(raw_line.strip())
            break
    return UnreadScan(tuple(unread), tuple(lines))
