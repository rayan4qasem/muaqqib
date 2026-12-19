r"""Repairs that use extra Tesseract readings to fix what the two-engine merge gets wrong.

:func:`muaqqib.ingest.arabic_ocr.fuse_transcriptions` merges Tesseract (``ara+eng``)
with the Arabic models. On 300 synthetic scans its remaining OCR failures had a few
systematic causes, each fixed here with one more cheap Tesseract run:

* Tesseract's mixed ``ara+eng`` model reads the ``HR`` of ``HR-2025-9593`` as ``18``
  and the ``S`` of an IBAN as ``$``; the English-only model reads them right
  (:func:`restore_latin_identifiers`).
* It splits or reverses an IBAN printed among Arabic words. Every ordering of the
  candidate pieces is tried and only one that passes the ISO 13616 mod-97 check is
  written back (:func:`repair_ibans`), so a repair cannot invent an IBAN.
* It reads ``ع`` as ``¢`` next to Western digits; the Arabic-only model does not
  (:func:`restore_arabic_letters`, :func:`restore_reference_prefix`).
* The fine-tuned Arabic recognizer gets a date's digits right but, where the
  detector cut the date into two boxes, puts the halves in the wrong order
  (``1/13 2025/1م`` for ``2025/11/13م``). A reading that has a whole date with
  exactly those digits puts it back (:func:`restore_split_dates`).
* On low-resolution scans a second reading of an enlarged copy disagrees with the
  first on different words; the Arabic models break the tie
  (:func:`vote_second_reading`).

Every function is pure: text in, text out.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Final

from muaqqib.arabic.identifiers import validate_iban
from muaqqib.arabic.normalize import normalize_for_matching, to_western_digits

_ARABIC_LETTER: Final = re.compile(r"[\u0621-\u064a]")
_ANY_DIGIT: Final = re.compile(r"[0-9٠-٩]")
# Line alignment: a matched pair scores its similarity minus this, a skipped line -0.3.
_LINE_GAP: Final = -0.3

# A token that may be a Latin identifier, and the shapes worth copying from English.
_LATIN_TOKEN: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9/\-]{5,}")
_LATIN_SHAPE: Final = re.compile(
    r"(?:[A-Z]{1,5}-?)?[0-9]+(?:[-/][0-9A-Z]+)*|SA[0-9]{22}|[A-Z]{2,5}[0-9][0-9A-Z]*"
)
_UPPER: Final = re.compile(r"[A-Z]")
_LATIN_MIN_RATIO: Final = 0.75

# IBAN pieces: Latin or digit tokens, maybe wrapped in quotes, dashes or brackets.
_IBAN_PIECE: Final = re.compile(r"^[\-\u2010$§\"“'(]*[A-Z0-9$]{2,}[.,:;)]*$")
_IBAN: Final = re.compile(r"SA\d{22}")
_IBAN_IN_TEXT: Final = re.compile(r"SA\d{2}(?:\s?[0-9A-Z]){20}")
_IBAN_CUE: Final = re.compile(r"آيبان|ايبان|أيبان|IBAN|الحساب|حساب")
_MAX_IBAN_PIECES: Final = 7
_IBAN_MIN_SCORE: Final = 0.5
_GARBLE: Final = re.compile(r"[0-9٠-٩$&%<>?؟+\u00d7/]")
_NUMBER_CHAR: Final = re.compile(r"[0-9٠-٩A-Z$]")

# Latin letters and symbols Tesseract's mixed model puts where an Arabic letter was.
_LATIN_OR_SYMBOL: Final = re.compile(r"[A-Za-z¢£€§©®°±µ¥|\\^~]")
_SEPARATOR: Final = re.compile(r"([/\\\-])")

_REFERENCE: Final = re.compile(
    r"^(\s*(?:ال)?رقم(?:\s+(?:الخطاب|المعاملة|المعامله|الصادر))?\s*[:؛.]?\s*)(.*)$"
)
_NOT_REFERENCE: Final = re.compile(r"ضريبي|هوي|إقام|اقام|سجل|آيبان|ايبان|جوال|هاتف|حساب")
# A reference opening with a lone digit where a letter belongs: ٣ ع/٣٥٧/٤٦ for م ع/٣٥٧/٤٦.
_DIGIT_FOR_LETTER: Final = re.compile(r"^[0-9٠-٩][\s.:]*([\u0621-\u064a])/")


# A whole date: year first or last, digits already Western.
_WHOLE_DATE: Final = re.compile(
    r"(?<![0-9/])(?:[0-9]{4}/[0-9]{1,2}/[0-9]{1,2}|[0-9]{1,2}/[0-9]{1,2}/[0-9]{4})(?![0-9/])"
)
_DATE_SUFFIX: Final = re.compile(r"هـ|ه|م")
_ARABIC_INDIC: Final = re.compile(r"[٠-٩]")
_INDIC_DIGITS: Final = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
_MAX_SPLIT_PIECES: Final = 3


def _norm(word: str) -> str:
    return normalize_for_matching(word)


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _norm(a), _norm(b), autojunk=False).ratio()


def _lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def align_lines(first: Sequence[str], second: Sequence[str]) -> list[tuple[str | None, str | None]]:
    """Pair two readings' lines in order; a line one reading missed pairs with ``None``.

    A global alignment on line similarity, so a line that one engine split or
    dropped does not shift every line after it.
    """
    rows, cols = len(first), len(second)
    score = [[0.0] * (cols + 1) for _ in range(rows + 1)]
    move = [[""] * (cols + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        score[i][0], move[i][0] = i * _LINE_GAP, "first"
    for j in range(1, cols + 1):
        score[0][j], move[0][j] = j * _LINE_GAP, "second"
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            score[i][j], move[i][j] = max(
                (
                    score[i - 1][j - 1] + _similarity(first[i - 1], second[j - 1]) + _LINE_GAP,
                    "pair",
                ),
                (score[i - 1][j] + _LINE_GAP, "first"),
                (score[i][j - 1] + _LINE_GAP, "second"),
            )
    pairs: list[tuple[str | None, str | None]] = []
    i, j = rows, cols
    while i or j:
        step = move[i][j]
        if step == "pair":
            pairs.append((first[i - 1], second[j - 1]))
            i, j = i - 1, j - 1
        elif step == "first":
            pairs.append((first[i - 1], None))
            i -= 1
        else:
            pairs.append((None, second[j - 1]))
            j -= 1
    return pairs[::-1]


def vote_second_reading(first: str, second: str, tiebreak: str) -> str:
    """Correct ``first`` with a second reading of the same page, ``tiebreak`` deciding.

    Where the two readings disagree, the second one's words are taken only if the
    tie-breaking reading (the Arabic models) contains them and does not contain the
    first one's. Everything else stays as ``first`` read it.

    Example:
        >>> vote_second_reading("إشعار بسداد المقابل العالي", "إشعار بسداد المقابل المالي",
        ...                     "اشعار بسداد المقابل المالي")
        'إشعار بسداد المقابل المالي'
    """
    first_lines, second_lines = _lines(first), _lines(second)
    tiebreaks = {a: b for a, b in align_lines(first_lines, _lines(tiebreak)) if a is not None and b}
    out: list[str] = []
    for line, other in align_lines(first_lines, second_lines):
        if line is None:
            continue
        if other is None:
            out.append(line)
            continue
        judge = " " + " ".join(_norm(w) for w in tiebreaks.get(line, "").split()) + " "
        out.append(_vote_line(line.split(), other.split(), judge))
    return "\n".join(out)


def _vote_line(words: list[str], others: list[str], judge: str) -> str:
    matcher = SequenceMatcher(
        None, [_norm(w) for w in words], [_norm(w) for w in others], autojunk=False
    )
    kept: list[str] = []
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        mine, theirs = words[a0:a1], others[b0:b1]
        if op != "equal":
            mine_n = " ".join(_norm(w) for w in mine)
            theirs_n = " ".join(_norm(w) for w in theirs)
            if theirs_n and f" {theirs_n} " in judge and not (mine_n and f" {mine_n} " in judge):
                kept += theirs
                continue
        kept += mine
    return " ".join(kept)


def restore_latin_identifiers(text: str, english: str) -> str:
    """Replace misread Latin identifiers with the English-only model's reading.

    A token holding digits is swapped for the most similar token that English
    Tesseract read on the same page, if that token carries capital letters (an
    identifier such as ``HR-2025-9593``, not a date) and is at least 75% similar.

    Example:
        >>> restore_latin_identifiers("الرقم: 18-2025-9593", "18-2025-9593 HR-2025-9593 :p8l")
        'الرقم: HR-2025-9593'
    """
    candidates = {
        token
        for token in _LATIN_TOKEN.findall(english)
        if _LATIN_SHAPE.fullmatch(token) and _UPPER.search(token)
    }

    def best(match: re.Match[str]) -> str:
        token = match.group(0)
        if not _ANY_DIGIT.search(token):
            return token
        scored = [
            (SequenceMatcher(None, token, c, autojunk=False).ratio(), c)
            for c in sorted(candidates)
            if abs(len(c) - len(token)) <= 3
        ]
        ratio, choice = max(scored, default=(0.0, token))
        return choice if ratio >= _LATIN_MIN_RATIO else token

    return _LATIN_TOKEN.sub(best, text)


def iban_candidates(text: str) -> list[str]:
    """Every valid IBAN that some run of Latin pieces on a line spells, in either order.

    Tesseract may print ``SA24 1009 … 6569`` as ``6569 … 1009 -SA24`` or read the
    ``S`` as ``$``. Only strings that pass the mod-97 check are returned.

    Example:
        >>> iban_candidates("الحساب رقم 6569 2654 3259 9058 1009 -SA24")
        ['SA2410099058325926546569']
    """
    found: list[str] = []
    for line in text.splitlines():
        tokens = line.split()
        for start in range(len(tokens)):
            for end in range(start + 1, min(len(tokens), start + _MAX_IBAN_PIECES) + 1):
                run = tokens[start:end]
                if not _IBAN_PIECE.match(run[-1]):
                    break
                for ordered in (run, run[::-1]):
                    joined = re.sub(r"[^A-Z0-9$]", "", "".join(ordered))
                    joined = re.sub(r"^[$5§]A", "SA", joined)
                    found += [
                        m.group(0)
                        for m in _IBAN.finditer(joined)
                        if validate_iban(m.group(0)).is_valid
                    ]
    return list(dict.fromkeys(found))


def _numberish(token: str) -> bool:
    """A token that belongs to a garbled number: digits, symbols, or a short letter run."""
    if _ARABIC_LETTER.search(token) and not _GARBLE.search(token):
        return len(token) <= 4
    return True


def _runs(tokens: Sequence[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        if _numberish(tokens[i]) and _NUMBER_CHAR.search(tokens[i]):
            j = i
            while j < len(tokens) and _numberish(tokens[j]):
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def _iban_score(run: Sequence[str], iban: str, cue: bool) -> float:
    def flat(tokens: Sequence[str]) -> str:
        return to_western_digits(re.sub(r"[^0-9٠-٩A-Z]", "", "".join(tokens)))

    score = max(
        SequenceMatcher(None, flat(run), iban).ratio(),
        SequenceMatcher(None, flat(run[::-1]), iban).ratio(),
    )
    return max(score, _IBAN_MIN_SCORE) + 0.15 if cue else score


def repair_ibans(text: str, readings: Sequence[str]) -> str:
    """Write each valid IBAN found in ``readings`` over its garbled copy in ``text``.

    The garbled copy is the run of number-like tokens most similar to the IBAN, on
    a line that names an account (``الآيبان``, ``الحساب``) if there is one. The
    IBAN is written in groups of four if the copy was grouped.
    """
    candidates = list(dict.fromkeys(c for r in readings for c in iban_candidates(r)))
    present = {re.sub(r"\s", "", m) for m in _IBAN_IN_TEXT.findall(text)}
    lines = text.split("\n")
    for iban in (c for c in candidates if c not in present):
        best: tuple[float, int, int, int] | None = None
        for index, line in enumerate(lines):
            cue = bool(_IBAN_CUE.search(line))
            if not cue and "A" not in line:
                continue
            tokens = line.split()
            for start, end in _runs(tokens):
                run = tokens[start:end]
                score = _iban_score(run, iban, cue)
                if len("".join(run)) >= 8 and (best is None or score > best[0]):
                    best = (score, index, start, end)
        if best is None or best[0] < _IBAN_MIN_SCORE:
            continue
        _, index, start, end = best
        tokens = lines[index].split()
        grouped = any(len(re.sub(r"\W", "", t)) == 4 for t in tokens[start:end])
        value = " ".join(iban[k : k + 4] for k in range(0, 24, 4)) if grouped else iban
        tail = re.search(r"[.،,]$", tokens[end - 1])
        value += tail.group(0) if tail else ""
        lines[index] = " ".join([*tokens[:start], value, *tokens[end:]])
    return "\n".join(lines)


def _arabic_piece(piece: str) -> bool:
    return bool(
        piece
        and _ARABIC_LETTER.fullmatch(piece[0])
        and not _LATIN_OR_SYMBOL.search(piece)
        and not _ANY_DIGIT.search(piece)
    )


def _restore_word(word: str, arabic: str) -> str:
    pieces, others = _SEPARATOR.split(word), _SEPARATOR.split(arabic)
    if len(pieces) != len(others):
        return word
    return "".join(
        other
        if _LATIN_OR_SYMBOL.search(piece) and not _ANY_DIGIT.search(piece) and _arabic_piece(other)
        else piece
        for piece, other in zip(pieces, others, strict=True)
    )


def restore_arabic_letters(text: str, arabic_only: str) -> str:
    """Undo Arabic letters read as Latin symbols, using the Arabic-only model.

    Words are compared piece by piece (split at ``/`` and ``-``), so in
    ``م ¢/2554/46`` only the ``¢`` is replaced.

    Example:
        >>> restore_arabic_letters("الرقم: م ¢/2554/46", "الرقم: م ع/2554/46")
        'الرقم: م ع/2554/46'
    """
    out: list[str] = []
    for line, other in align_lines(text.split("\n"), _lines(arabic_only)):
        if line is None:
            continue
        if other is None:
            out.append(line)
            continue
        words, others = line.split(), other.split()
        matcher = SequenceMatcher(
            None, [_norm(w) for w in words], [_norm(w) for w in others], autojunk=False
        )
        for op, a0, a1, b0, b1 in matcher.get_opcodes():
            if op == "replace" and a1 - a0 == b1 - b0:
                for k in range(a1 - a0):
                    words[a0 + k] = _restore_word(words[a0 + k], others[b0 + k])
        out.append(" ".join(words))
    return "\n".join(out)


def _reference_match(line: str) -> re.Match[str] | None:
    match = _REFERENCE.match(line)
    if match is None or _NOT_REFERENCE.search(line[:40]):
        return None
    return match


def restore_reference_prefix(text: str, readings: Sequence[str]) -> str:
    """Put back the reference number's opening letters where a digit took their place.

    The Arabic models read the ``م`` of ``م ع/٣٥٧/٤٦`` as ``٣``. If a Tesseract
    reading opens the same reference with letters before ``ع/``, those letters are
    used; the digits after them are left as they were.

    Example:
        >>> restore_reference_prefix("الرقم: ٣ ع/٣٥٧/٤٦", ["الرقم: م ع/7؟//ا0؟"])
        'الرقم: م ع/٣٥٧/٤٦'
    """
    lines = text.split("\n")
    for index, line in enumerate(lines):
        match = _reference_match(line)
        if match is None:
            continue
        value = match.group(2)
        slip = _DIGIT_FOR_LETTER.match(value)
        if slip is None:
            break
        letter = slip.group(1)
        for reading in readings:
            prefix = _reference_prefix(reading, letter)
            if prefix:
                lines[index] = match.group(1) + prefix + value[slip.start(1) :]
                return "\n".join(lines)
        break
    return "\n".join(lines)


def _reference_prefix(reading: str, letter: str) -> str | None:
    for line in reading.splitlines():
        match = _reference_match(line)
        if match is None:
            continue
        found = re.match(r"^((?:[\u0621-\u064a]+\s)+)" + re.escape(letter) + "/", match.group(2))
        return found.group(1) if found else None
    return None


def _digits(text: str) -> str:
    return "".join(sorted(ch for ch in to_western_digits(text) if ch.isdigit()))


def _split_date(words: Sequence[str], dates: Sequence[str]) -> tuple[int, int, str] | None:
    """A stretch of ``words`` holding exactly one of ``dates``' digits, but not the date."""
    for start, word in enumerate(words):
        if not _ANY_DIGIT.search(word):
            continue
        for end in range(start + 2, min(start + _MAX_SPLIT_PIECES, len(words)) + 1):
            stretch = words[start:end]
            if not all(_ANY_DIGIT.search(w) for w in stretch):
                break
            joined = to_western_digits(" ".join(stretch))
            if _WHOLE_DATE.search(joined):
                break
            digits = _digits(joined)
            for found in dates:
                if _digits(found) == digits:
                    return start, end, found
    return None


def _rewrite_date(stretch: Sequence[str], found: str, other_suffix: str) -> str:
    """``found`` in the stretch's digit script, with the stretch's suffix if it had one."""
    joined = "".join(stretch)
    if _ARABIC_INDIC.search(joined):
        found = found.translate(_INDIC_DIGITS)
    suffix = _DATE_SUFFIX.search(joined)
    mark = suffix.group(0) if suffix else other_suffix
    return found + ("هـ" if mark == "ه" else mark)


def _repair_dates_in_line(line: str, other: str) -> str:
    western = to_western_digits(other)
    dates = {
        m.group(0): _DATE_SUFFIX.match(western, m.end()) for m in _WHOLE_DATE.finditer(western)
    }
    if not dates:
        return line
    words = line.split()
    while (hit := _split_date(words, list(dates))) is not None:
        start, end, found = hit
        suffix = dates.pop(found)
        new = _rewrite_date(words[start:end], found, suffix.group(0) if suffix else "")
        words[start:end] = [new]
    return " ".join(words)


def restore_split_dates(text: str, readings: Sequence[str]) -> str:
    """Put back dates whose halves ``text`` holds in the wrong order.

    A stretch of up to three words with digits but no whole date is replaced by a
    whole date from another reading of the same line only if the two hold exactly
    the same digits, so the repair can reorder digits but never change one. The
    date is written in the stretch's digit script, with its ``هـ`` or ``م``.

    Example:
        >>> restore_split_dates("الموافق: 1/13 2025/1م", ["الموافق: 2025/11/13م"])
        'الموافق: 2025/11/13م'
        >>> restore_split_dates("الموافق: 1/13 2025/1م", ["الموافق: 2025/11/18م"])
        'الموافق: 1/13 2025/1م'
    """
    lines = text.split("\n")
    for reading in readings:
        if not reading.strip():
            continue
        pairs = align_lines(lines, _lines(reading))
        lines = [
            _repair_dates_in_line(line, other) if other else line
            for line, other in pairs
            if line is not None
        ]
    return "\n".join(lines)
