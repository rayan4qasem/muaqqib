"""Orthographic normalization of Arabic text (README section 5.1 to 5.3).

Normalization is for *matching*: comparing, searching and deduplicating. It is never
applied to text shown to a person. Every call therefore returns the original text
alongside the normalized form, plus an offset map, so a match found in normalized
text can be highlighted in the original.

Each transformation is optional because some of them lose information:
``ة`` → ``ه`` merges مدرسة with مدرسه, and ``ى`` → ``ي`` merges على with علي.
Those merges are right for fuzzy matching and wrong for display or for
anything that needs to tell those words apart.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from muaqqib.arabic._types import Span
from muaqqib.arabic.bidi import BIDI_CONTROLS

# --- Character tables ---------------------------------------------------------

ARABIC_INDIC_DIGITS: Final = "٠١٢٣٤٥٦٧٨٩"
EXTENDED_ARABIC_INDIC_DIGITS: Final = "۰۱۲۳۴۵۶۷۸۹"  # Persian / Urdu
WESTERN_DIGITS: Final = "0123456789"

ARABIC_DECIMAL_SEPARATOR: Final = chr(0x066B)
ARABIC_THOUSANDS_SEPARATOR: Final = chr(0x066C)

TATWEEL: Final = "ـ"  # ـ (kashida, used to stretch words)

_ALEF_VARIANTS: Final = frozenset("أإآٱ")
_TEH_MARBUTA: Final = "ة"
_ALEF_MAKSURA: Final = "ى"
# Persian/Urdu letter forms that OCR engines and some keyboards emit for Arabic text.
_PERSIAN_TO_ARABIC: Final = {
    "ک": "ك",
    "ی": "ي",
    "ے": "ي",
    chr(0x06D5): "ه",
}  # last: ARABIC LETTER AE

_TO_WESTERN: Final = {
    **dict(zip(ARABIC_INDIC_DIGITS, WESTERN_DIGITS, strict=True)),
    **dict(zip(EXTENDED_ARABIC_INDIC_DIGITS, WESTERN_DIGITS, strict=True)),
    ARABIC_DECIMAL_SEPARATOR: ".",
    ARABIC_THOUSANDS_SEPARATOR: ",",
}
_TO_ARABIC_INDIC: Final = {
    **dict(zip(WESTERN_DIGITS, ARABIC_INDIC_DIGITS, strict=True)),
    **dict(zip(EXTENDED_ARABIC_INDIC_DIGITS, ARABIC_INDIC_DIGITS, strict=True)),
}
_WESTERN_TRANSLATION: Final = str.maketrans("".join(_TO_WESTERN), "".join(_TO_WESTERN.values()))
_ARABIC_INDIC_TRANSLATION: Final = str.maketrans(
    "".join(_TO_ARABIC_INDIC), "".join(_TO_ARABIC_INDIC.values())
)


def is_diacritic(char: str) -> bool:
    """Return True for Arabic tashkeel and Quranic annotation marks.

    Covers harakat, tanween, shadda and sukun (U+064B-U+065F), the superscript
    (dagger) alef U+0670, honorific and Quranic marks U+0610-U+061A and U+06D6-U+06ED.
    """
    code = ord(char)
    return (
        0x064B <= code <= 0x065F
        or code == 0x0670
        or 0x0610 <= code <= 0x061A
        or (0x06D6 <= code <= 0x06ED and code not in (0x06E5, 0x06E6))  # small waw/yeh
    )


def _is_presentation_form(char: str) -> bool:
    code = ord(char)
    return 0xFB50 <= code <= 0xFDFF or 0xFE70 <= code <= 0xFEFF


# --- Options and result -------------------------------------------------------


class DigitMode(StrEnum):
    """What to do with digits during normalization."""

    WESTERN = "western"
    ARABIC_INDIC = "arabic_indic"
    KEEP = "keep"


@dataclass(frozen=True, slots=True)
class NormalizationOptions:
    """Which transformations :func:`normalize` applies. Defaults suit matching."""

    fold_presentation_forms: bool = True
    strip_bidi_controls: bool = True
    strip_diacritics: bool = True
    strip_tatweel: bool = True
    unify_alef: bool = True
    unify_teh_marbuta: bool = True
    unify_alef_maksura: bool = True
    unify_persian_letters: bool = True
    digits: DigitMode = DigitMode.WESTERN


MATCHING: Final = NormalizationOptions()
"""Aggressive folding for search and deduplication (the default)."""

DISPLAY_SAFE: Final = NormalizationOptions(
    strip_diacritics=False,
    strip_tatweel=True,
    unify_alef=False,
    unify_teh_marbuta=False,
    unify_alef_maksura=False,
)
"""Only changes that never alter meaning: encoding clean-up, bidi marks, tatweel, digits."""


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """Normalized text together with the original it came from.

    ``source_index[i]`` is the offset in ``original`` of the character that produced
    ``normalized[i]``. Removed characters (diacritics, tatweel) have no entry.
    """

    original: str
    normalized: str
    source_index: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.source_index) != len(self.normalized):
            msg = "source_index must have one entry per normalized character"
            raise ValueError(msg)

    def to_original_span(self, span: Span) -> Span:
        """Map a span of ``normalized`` back to the matching span of ``original``.

        The returned span runs up to the next character that survived normalization,
        so diacritics trailing a matched word are included in the highlight.
        """
        if span.end > len(self.normalized):
            msg = f"span {span} is outside normalized text of length {len(self.normalized)}"
            raise ValueError(msg)
        if len(span) == 0:
            at = self.source_index[span.start] if span.start < len(self.normalized) else None
            pos = len(self.original) if at is None else at
            return Span(pos, pos)
        start = self.source_index[span.start]
        last = self.source_index[span.end - 1]
        if span.end < len(self.normalized) and self.source_index[span.end] > last:
            end = self.source_index[span.end]
        elif span.end == len(self.normalized):
            end = len(self.original)
        else:  # several normalized chars came from one original char (a ligature)
            end = last + 1
        return Span(start, end)

    def original_text(self, span: Span) -> str:
        """Return the original text covered by a span of the normalized text."""
        return self.to_original_span(span).slice(self.original)


# --- Pipeline -----------------------------------------------------------------

# Each step maps (char, source offset) pairs to new pairs, so offsets survive
# deletions (diacritics), substitutions (alef forms) and expansions (ligatures).
_Pairs = list[tuple[str, int]]


def _compose(text: str) -> _Pairs:
    """Apply NFC per base-plus-marks cluster, keeping offsets where nothing changes.

    This turns a decomposed ``ا`` + U+0653 into ``آ`` so that alef unification and
    diacritic stripping behave the same on composed and decomposed input.
    """
    out: _Pairs = []
    i = 0
    while i < len(text):
        j = i + 1
        while j < len(text) and unicodedata.combining(text[j]):
            j += 1
        cluster = text[i:j]
        composed = unicodedata.normalize("NFC", cluster)
        if composed == cluster:
            out.extend((c, i + k) for k, c in enumerate(cluster))
        else:
            out.extend((c, i) for c in composed)
        i = j
    return out


def _fold_presentation_forms(pairs: _Pairs) -> _Pairs:
    out: _Pairs = []
    for char, src in pairs:
        if _is_presentation_form(char):
            out.extend((c, src) for c in unicodedata.normalize("NFKC", char))
        else:
            out.append((char, src))
    return out


def _map_chars(pairs: _Pairs, table: dict[str, str]) -> _Pairs:
    return [(table.get(char, char), src) for char, src in pairs]


def _build_table(options: NormalizationOptions) -> dict[str, str]:
    table: dict[str, str] = {}
    if options.unify_alef:
        table.update(dict.fromkeys(_ALEF_VARIANTS, "ا"))
    if options.unify_teh_marbuta:
        table[_TEH_MARBUTA] = "ه"
    if options.unify_alef_maksura:
        table[_ALEF_MAKSURA] = "ي"
    if options.unify_persian_letters:
        table.update(_PERSIAN_TO_ARABIC)
    if options.digits is DigitMode.WESTERN:
        table.update(_TO_WESTERN)
    elif options.digits is DigitMode.ARABIC_INDIC:
        table.update(_TO_ARABIC_INDIC)
    return table


def normalize(text: str, options: NormalizationOptions = MATCHING) -> NormalizedText:
    """Normalize Arabic text for matching, keeping the original and an offset map.

    Args:
        text: Any text; non-Arabic characters pass through unchanged.
        options: Which transformations to apply. Defaults to :data:`MATCHING`.

    Returns:
        A :class:`NormalizedText` holding the original, the normalized form and the
        offset map between them.

    Example:
        >>> normalize("مُعَقِّب رقم ١٤٤٧").normalized
        'معقب رقم 1447'
    """
    pairs = _compose(text)
    if options.fold_presentation_forms:
        pairs = _fold_presentation_forms(pairs)
    if options.strip_bidi_controls:
        pairs = [(c, s) for c, s in pairs if c not in BIDI_CONTROLS]
    if options.strip_diacritics:
        pairs = [(c, s) for c, s in pairs if not is_diacritic(c)]
    if options.strip_tatweel:
        pairs = [(c, s) for c, s in pairs if c != TATWEEL]
    pairs = _map_chars(pairs, _build_table(options))
    return NormalizedText(
        original=text,
        normalized="".join(c for c, _ in pairs),
        source_index=tuple(s for _, s in pairs),
    )


# --- Convenience functions ----------------------------------------------------


def normalize_for_matching(text: str) -> str:
    """Return only the normalized string, using the :data:`MATCHING` options."""
    return normalize(text).normalized


def strip_diacritics(text: str) -> str:
    """Remove tashkeel and Quranic marks, leaving letters and everything else intact."""
    return "".join(c for c in unicodedata.normalize("NFC", text) if not is_diacritic(c))


def strip_tatweel(text: str) -> str:
    """Remove tatweel (kashida) characters."""
    return text.replace(TATWEEL, "")


def to_western_digits(text: str) -> str:
    """Convert Arabic-Indic and Persian digits (and Arabic separators) to ASCII."""
    return text.translate(_WESTERN_TRANSLATION)


def to_arabic_indic_digits(text: str) -> str:
    """Convert ASCII and Persian digits to Arabic-Indic digits (٠-٩)."""
    return text.translate(_ARABIC_INDIC_TRANSLATION)


def equivalent(a: str, b: str, options: NormalizationOptions = MATCHING) -> bool:
    """Return True if two strings are the same after normalization."""
    return normalize(a, options).normalized == normalize(b, options).normalized


def find_all(text: str, needle: str, options: NormalizationOptions = MATCHING) -> list[Span]:
    """Find every occurrence of ``needle`` in ``text``, ignoring orthographic variation.

    Both strings are normalized with the same options; the returned spans are
    offsets into the *original* ``text``, ready for highlighting.
    """
    haystack = normalize(text, options)
    target = normalize(needle, options).normalized
    if not target:
        return []
    spans: list[Span] = []
    start = haystack.normalized.find(target)
    while start != -1:
        spans.append(haystack.to_original_span(Span(start, start + len(target))))
        start = haystack.normalized.find(target, start + len(target))
    return spans
