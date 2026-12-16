r"""Find letters that stop before they end (README sections 7.1 and 8).

A letter cut off by a bad scan, a page that did not upload or a copy-paste that
stopped early can still yield a clean header: reference, date, subject, recipient.
Every field then validates, and nothing says that the part with the deadline or
the list of requested documents is missing. This module is a model-free check
that runs on every document, whichever extractor read it.

Saudi official letters open the body with a greeting that ends in وبعد
(السلام عليكم ورحمة الله وبركاته، وبعد / تحية طيبة وبعد) and usually close it
with a sign-off formula (وتقبلوا خالص التحية والتقدير، وتفضلوا بقبول فائق الاحترام،
والسلام عليكم، وبالله التوفيق) and a signature block of short lines. Many letters
skip the formula and go straight to the signature, so a missing sign-off alone
proves nothing. A letter is judged cut off when, after its opening, it has no
sign-off **and** either no body at all or a last line that is running prose
stopped without punctuation, where a signature would be.

Text with no opening (a form, a table, an English letter) is not judged, so the
check cannot fire on a document that never had a sign-off.

Matching runs on normalized text, so diacritics, hamza forms, ة/ه spellings and
tatweel do not matter.

Example:
    >>> scan_for_truncation("وبعد:\nنفيدكم بأنه تقرر قبول طلبكم بعد استكمال").truncated
    True
    >>> scan_for_truncation("وبعد:\nنفيدكم بأنه تقرر قبول طلبكم.\nمدير الإدارة").truncated
    False
    >>> scan_for_truncation("نموذج طلب\nالاسم: ____").truncated
    False
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from muaqqib.arabic.normalize import normalize_for_matching

# Patterns run on MATCHING-normalized text: أ/إ/آ → ا, ة → ه, ى → ي, no diacritics.
_OPENING: Final = re.compile(r"(?:^|[\s،,.:؛])و\s?بعد(?:\s*[:،,.]|\s*$)", re.M)
_SIGN_OFF: Final = re.compile(
    r"تقبلوا"  # وتقبلوا خالص التحية / تقبلوا تحياتنا
    r"|تفضلوا\s+بقبول"  # وتفضلوا بقبول فائق الاحترام
    r"|(?:خالص|اطيب|اجمل|فائق)\s+(?:ال)?(?:تحي|تقدير|احترام|شكر)"
    r"|مع\s+(?:ال)?(?:تحيه|تحيات|شكر|تقدير)"
    r"|(?:لكم|منا)\s+(?:جزيل\s+)?(?:ال)?شكر"
    r"|شاكرين|ودمتم|وبالله\s+التوفيق|والله\s+(?:الموفق|ولي\s+التوفيق)"
    r"|والسلام\s+عليكم"
)
# Punctuation a finished sentence, list lead-in or signature underline may end with.
_FINISHED: Final = re.compile(r"[.!?؟:،,؛;…_)»\"]\s*$")
# A last line this long with no closing punctuation is prose, not a signature.
MIN_PROSE_WORDS: Final = 6


@dataclass(frozen=True, slots=True)
class TruncationScan:
    """Whether the letter body was opened and never closed."""

    has_opening: bool
    has_sign_off: bool
    ends_mid_sentence: bool

    @property
    def truncated(self) -> bool:
        """The body opened, no sign-off followed, and the text stops mid-sentence."""
        return self.has_opening and not self.has_sign_off and self.ends_mid_sentence

    def describe(self) -> str:
        """A one-line reason for a reviewer."""
        return "letter stops mid-sentence before its sign-off: text after the cut may be missing"


def _ends_mid_sentence(body: str) -> bool:
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    if not lines:
        return True  # greeting and nothing after it
    last = lines[-1]
    return len(last.split()) >= MIN_PROSE_WORDS and not _FINISHED.search(last)


def scan_for_truncation(text: str) -> TruncationScan:
    """Check whether a letter stops before its sign-off. Pure, no model."""
    folded = normalize_for_matching(text)
    opening = _OPENING.search(folded)
    if opening is None:
        return TruncationScan(has_opening=False, has_sign_off=False, ends_mid_sentence=False)
    body = folded[opening.end() :]
    return TruncationScan(
        has_opening=True,
        has_sign_off=_SIGN_OFF.search(body) is not None,
        ends_mid_sentence=_ends_mid_sentence(body),
    )
