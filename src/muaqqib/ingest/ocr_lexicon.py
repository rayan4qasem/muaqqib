r"""Fix OCR dot slips in common administrative words with a word list (README 5.2).

Arabic letters that share a written skeleton differ only in their dots: ``ن`` and
``ئ``, ``ب`` and ``ت``, ``ح`` and ``خ``. Faded or blurred scans lose dots, so OCR
reads ``الإنشائية`` as ``الإنشانية`` and ``التجاري`` as ``النجاري``. Those words
are the vocabulary of every government letter, so a short list of them
(``admin_words.txt``, about 600 words) can put the dots back.

A word is replaced only when all of these hold, so a correct word the list does not
know (a family name, a rare term) is left alone:

* it is Arabic letters only and not already in the list (after stripping a prefix
  such as ``و``, ``ب``, ``ال`` or ``بال``);
* it has at least :data:`MIN_LETTERS` letters;
* exactly one listed word has the same skeleton and differs in at most
  :data:`MAX_DOT_SLIPS` letters, each a letter of the same skeleton. Two or more
  candidates means the reading is ambiguous and the word is kept.

Numbers, Latin text and punctuation are never touched.

Example:
    >>> correct_text("إدارة الرخص الإنشانية")
    'إدارة الرخص الإنشائية'
    >>> correct_text("رقم السجل النجاري: ١٠١٠٠٠٠٠٠٠")
    'رقم السجل التجاري: ١٠١٠٠٠٠٠٠٠'
    >>> correct_text("خالد بن سعد العطيري")
    'خالد بن سعد العطيري'
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Final

MIN_LETTERS: Final = 5
"""Shorter words have too many dotted neighbours to correct safely."""
MAX_DOT_SLIPS: Final = 1
"""How many letters may have lost or gained dots in one word."""

# Letters that share a skeleton (rasm) and differ only in dots or hamza.
_SKELETON_GROUPS: Final = (
    "بتثنيئى",
    "جحخ",
    "دذ",
    "رز",
    "سش",
    "صض",
    "طظ",
    "عغ",
    "فق",
    "هة",
    "اأإآ",
    "وؤ",
)
_SKELETON: Final[dict[str, str]] = {ch: group[0] for group in _SKELETON_GROUPS for ch in group}
_PREFIXES: Final = ("", "و", "ف", "ب", "ل", "ال", "وال", "بال", "فال", "لل", "ولل", "وب", "ول")
_ARABIC_WORD: Final = re.compile(r"[\u0621-\u064a]+")


def skeleton(word: str) -> str:
    """The word with dots and hamza dropped: letters that look alike become one.

    Example:
        >>> skeleton("الإنشائية") == skeleton("الإنشانية")
        True
    """
    return "".join(_SKELETON.get(ch, ch) for ch in word)


@dataclass(frozen=True, slots=True)
class Lexicon:
    """A word list indexed by skeleton."""

    words: frozenset[str]
    by_skeleton: Mapping[str, tuple[str, ...]]

    @classmethod
    def from_words(cls, words: Iterable[str]) -> Lexicon:
        """Index ``words`` (blank lines and ``#`` comments are skipped)."""
        clean = {w.strip() for w in words if w.strip() and not w.lstrip().startswith("#")}
        index: dict[str, set[str]] = defaultdict(set)
        for word in clean:
            index[skeleton(word)].add(word)
        return cls(frozenset(clean), {k: tuple(sorted(v)) for k, v in index.items()})

    def known(self, word: str) -> bool:
        """True if ``word`` is listed, with or without one of the usual prefixes."""
        return any(
            word.startswith(prefix) and word[len(prefix) :] in self.words for prefix in _PREFIXES
        )

    def correction(self, word: str) -> str | None:
        """The one listed word ``word`` is a dot slip of, or ``None``."""
        if len(word) < MIN_LETTERS or self.known(word):
            return None
        found: set[str] = set()
        for prefix in _PREFIXES:
            if not word.startswith(prefix):
                continue
            stem = word[len(prefix) :]
            if len(stem) < MIN_LETTERS - 1:
                continue
            for candidate in self.by_skeleton.get(skeleton(stem), ()):
                slips = sum(a != b for a, b in zip(stem, candidate, strict=True))
                if slips <= MAX_DOT_SLIPS:
                    found.add(prefix + candidate)
        return found.pop() if len(found) == 1 else None


@cache
def admin_lexicon() -> Lexicon:
    """The bundled administrative word list."""
    text = resources.files(__package__).joinpath("admin_words.txt").read_text(encoding="utf-8")
    return Lexicon.from_words(text.splitlines())


def correct_text(text: str, lexicon: Lexicon | None = None) -> str:
    """Put back dots OCR lost in listed administrative words; see the module docstring."""
    words = lexicon or admin_lexicon()

    def fix(match: re.Match[str]) -> str:
        return words.correction(match.group(0)) or match.group(0)

    return _ARABIC_WORD.sub(fix, text)
