"""Bidirectional text in logical order (README section 5.6).

Arabic letters often contain Latin reference numbers, emails and company names:
``بالإشارة إلى خطابكم رقم REF-2024/117``. Everything here works on *logical* order
(the order characters are stored and typed in), never on visual order (the order
they appear on screen), so character offsets stay correct for slicing and search.

Two practical problems are handled:

* Invisible bidi control characters (LRM, RLM, embeddings, isolates) are inserted by
  word processors, PDF extraction and copy-paste. They break regexes and equality
  checks silently, so :func:`strip_bidi_controls` removes them.
* Latin runs inside Arabic text need to be found with exact offsets
  (:func:`find_ltr_segments`) and, for display, wrapped in isolates so punctuation
  does not jump to the wrong side (:func:`isolate_ltr_segments`).
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from muaqqib.arabic._types import Span

LRM: Final = "\u200e"
RLM: Final = "\u200f"
ALM: Final = "\u061c"
LRI: Final = "\u2066"
RLI: Final = "\u2067"
FSI: Final = "\u2068"
PDI: Final = "\u2069"

BIDI_CONTROLS: Final = frozenset(
    [LRM, RLM, ALM, LRI, RLI, FSI, PDI, *map(chr, range(0x202A, 0x202F))],  # LRE..RLO
)
"""Marks, embeddings, overrides and isolates (Unicode bidi class B/S excluded)."""

# Characters that join Latin tokens into one reference: REF-2024/117, a.b@c.sa, A&B
_CONNECTORS: Final = frozenset("-/._@:#+&")


class Direction(StrEnum):
    """Strong direction of a character or a paragraph."""

    LTR = "ltr"
    RTL = "rtl"
    NEUTRAL = "neutral"


@dataclass(frozen=True, slots=True)
class Segment:
    """A run of text with its logical-order span in the source string."""

    span: Span
    text: str


def strip_bidi_controls(text: str) -> str:
    """Remove invisible bidi control characters; all other text is unchanged."""
    return "".join(c for c in text if c not in BIDI_CONTROLS)


def char_direction(char: str) -> Direction:
    """Classify one character by its Unicode bidi class.

    Arabic and Hebrew letters (AL, R) are RTL; Latin letters (L) are LTR; digits,
    punctuation, spaces and marks are neutral for this purpose.
    """
    bidi_class = unicodedata.bidirectional(char)
    if bidi_class in ("R", "AL"):
        return Direction.RTL
    if bidi_class == "L":
        return Direction.LTR
    return Direction.NEUTRAL


def base_direction(text: str) -> Direction:
    """Paragraph direction from the first strong character (Unicode rules P2-P3)."""
    for char in text:
        direction = char_direction(char)
        if direction is not Direction.NEUTRAL:
            return direction
    return Direction.NEUTRAL


def _is_ltr_token_char(char: str) -> bool:
    return unicodedata.bidirectional(char) in ("L", "EN")  # Latin letters, ASCII digits


def find_ltr_segments(text: str) -> list[Segment]:
    """Find Latin runs (references, emails, names, Western numbers) in logical order.

    A segment starts and ends with a Latin letter or Western digit. Inside it,
    connectors (``- / . _ @ : # + &``) and single spaces are kept when another Latin
    character follows, so ``REF-2024/117`` and ``Saudi Aramco`` are one segment each,
    while trailing punctuation such as a full stop is left out.

    Example:
        >>> text = "بالإشارة إلى خطابكم رقم REF-2024/117 بتاريخ ١٤٤٧/٠٣/٠٢هـ"
        >>> [s.text for s in find_ltr_segments(text)]
        ['REF-2024/117']
    """
    segments: list[Segment] = []
    i, n = 0, len(text)
    while i < n:
        if not _is_ltr_token_char(text[i]):
            i += 1
            continue
        end = j = i  # end: last Latin character seen; j: scan position
        while j + 1 < n:
            nxt = text[j + 1]
            if _is_ltr_token_char(nxt):
                end = j + 1
            elif nxt not in _CONNECTORS and (nxt != " " or text[j] == " "):
                break
            j += 1
        segments.append(Segment(Span(i, end + 1), text[i : end + 1]))
        i = end + 1
    return segments


def isolate_ltr_segments(text: str) -> str:
    """Wrap each Latin segment in LRI ... PDI so it renders correctly inside Arabic.

    Without isolation, ``رقم REF-2024/117.`` can display with the hyphen or the full
    stop on the wrong side. Isolates are invisible and :func:`strip_bidi_controls`
    removes them again, so the operation is reversible.
    """
    parts: list[str] = []
    cursor = 0
    for segment in find_ltr_segments(text):
        parts.extend((text[cursor : segment.span.start], LRI, segment.text, PDI))
        cursor = segment.span.end
    parts.append(text[cursor:])
    return "".join(parts)
