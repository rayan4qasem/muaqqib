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

A second repair, :func:`restore_listed_words`, uses the list to choose between two
engines' readings of the same words: where the main reading has a word the list
does not know and another engine read listed words in its place, the listed words
win. The fine-tuned recognizer reads ``يوماً`` as ``ريوماً`` or splits ``الموافق``
into ``الموا وافق`` on a few heavy scans; Tesseract, which spells those common words
well, puts them back, and the deadline and the Gregorian date are found again.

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
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cache
from importlib import resources
from typing import Final

from muaqqib.arabic.normalize import normalize_for_matching
from muaqqib.ingest.ocr_repair import align_lines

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
_NOT_A_WORD: Final = re.compile(r"[0-9٠-٩۰-۹A-Za-z]")
_EDGES: Final = re.compile(r"^[^\u0621-\u064a]+|[^\u0621-\u064a]+$")
_MARKS: Final = re.compile(r"[\u0640\u064b-\u0652]")
MIN_WORD_SIMILARITY: Final = 0.6
"""How alike the two readings' letters must be for one to replace the other."""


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


def _listed(word: str, lexicon: Lexicon) -> bool:
    core = _MARKS.sub("", _EDGES.sub("", word))
    return _ARABIC_WORD.fullmatch(core) is not None and lexicon.known(core)


def _letters_ratio(first: Sequence[str], second: Sequence[str]) -> float:
    a, b = normalize_for_matching("".join(first)), normalize_for_matching("".join(second))
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _choose(mine: Sequence[str], theirs: Sequence[str], lexicon: Lexicon) -> Sequence[str]:
    """``theirs`` if every word of it is listed, ``mine`` is not, and the letters are alike."""
    if (
        mine
        and theirs
        and all(_listed(w, lexicon) for w in theirs)
        and not all(_listed(w, lexicon) for w in mine)
        and _letters_ratio(mine, theirs) >= MIN_WORD_SIMILARITY
    ):
        return theirs
    return mine


def _leading_words(words: Sequence[str]) -> int:
    """How many words at the start hold no digit or Latin letter."""
    count = 0
    while count < len(words) and not _NOT_A_WORD.search(words[count]):
        count += 1
    return count


def _repair_stretch(mine: Sequence[str], theirs: Sequence[str], lexicon: Lexicon) -> list[str]:
    """Judge the plain words at each end of a stretch; numbers in between stay ``mine``."""
    head_mine, head_theirs = _leading_words(mine), _leading_words(theirs)
    head = list(_choose(mine[:head_mine], theirs[:head_theirs], lexicon))
    rest_mine, rest_theirs = mine[head_mine:], theirs[head_theirs:]
    tail_mine = _leading_words(rest_mine[::-1])
    tail_theirs = _leading_words(rest_theirs[::-1])
    if not rest_theirs or tail_mine == len(rest_mine) or tail_theirs == len(rest_theirs):
        return head + list(rest_mine)
    cut_mine, cut_theirs = len(rest_mine) - tail_mine, len(rest_theirs) - tail_theirs
    tail = _choose(rest_mine[cut_mine:], rest_theirs[cut_theirs:], lexicon)
    return head + list(rest_mine[:cut_mine]) + list(tail)


def _repair_line(line: str, other: str, lexicon: Lexicon) -> str:
    words, others = line.split(), other.split()
    matcher = SequenceMatcher(
        None,
        [normalize_for_matching(w) for w in words],
        [normalize_for_matching(w) for w in others],
        autojunk=False,
    )
    out: list[str] = []
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        mine = words[a0:a1]
        out += _repair_stretch(mine, others[b0:b1], lexicon) if op == "replace" else mine
    return " ".join(out)


def restore_listed_words(text: str, reading: str, lexicon: Lexicon | None = None) -> str:
    """Take listed words from ``reading`` where ``text`` read something the list lacks.

    Lines are aligned, then words. Where the two disagree, the plain words at each
    end of the disagreement (no digits, no Latin) are compared: ``reading``'s words
    replace ``text``'s only if every one of them is a listed administrative word,
    at least one of ``text``'s is not, and their letters are at least
    :data:`MIN_WORD_SIMILARITY` alike. Numbers, references and names always stay as
    ``text`` read them. Lines ``reading`` lacks are kept; lines only it has are not
    added.

    Example:
        >>> restore_listed_words("خلال خمسة عشر ريوماً من تاريخه",
        ...                      "خلال خمسة عشر يوماً من تاريخه")
        'خلال خمسة عشر يوماً من تاريخه'
        >>> restore_listed_words("الموا وافق: ٢٠٢٥/١٠/٠٨م", "الموافق: 18/(١/:8 0م")
        'الموافق: ٢٠٢٥/١٠/٠٨م'
    """
    words = lexicon or admin_lexicon()
    lines = [line for line in text.splitlines() if line.strip()]
    others = [line for line in reading.splitlines() if line.strip()]
    return "\n".join(
        _repair_line(line, other, words) if other else line
        for line, other in align_lines(lines, others)
        if line is not None
    )
