r"""Arabic-trained OCR, and a router that pairs it with Tesseract (README section 5.7).

Tesseract's ``ara`` model reads Arabic letters and Western digits well but turns
Arabic-Indic numerals into look-alike Latin glyphs: on the scanned evals it got 15%
of Arabic-Indic digits right, so a Hijri date written ``١٤٤٦/٠٧/٢١`` rarely
survived. mawshor's models (an Arabic FAST detector and an Arabic PARSeq recognizer,
served through OnnxTR on CPU) read Arabic-Indic digits at 87% but mangle Western
digits and Latin references such as ``HR-2025-9561``. Neither wins alone; routed
per page, the pair read the Hijri issue date on 14 of 15 scans instead of 6.

* :class:`OnnxArabicOcr` runs the Arabic models. It needs the optional extra:
  ``uv sync --extra ocr-arabic``. The models download from Hugging Face on first use.
* :class:`RoutedOcr` runs both engines and merges them word by word
  (:func:`fuse_transcriptions`): letters from Tesseract, which spells Arabic words
  better, and numbers from the engine that reads this page's digit script
  (:func:`pick_transcription`). On the scanned evals that halved the character
  error rate of keeping one engine's text per page (4.1% to 2.0%).
  Where both engines read the reference number's letters and they disagree, it
  says so in :attr:`OcrResult.warnings`, and validation sends the document to a
  person: mawshor can misread ``م ع`` as ``ح ع`` with 98% confidence, which no
  checksum or grounding test catches.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any, Final

from muaqqib.arabic.normalize import normalize_for_matching
from muaqqib.ingest.loader import LoadedDocument, SourceKind
from muaqqib.ingest.ocr import OcrEngine, OcrError, OcrResult, TesseractOcr
from muaqqib.llm import Usage

if TYPE_CHECKING:
    from onnxtr.models.predictor.predictor import OCRPredictor

DETECTOR_REPO: Final = "madskills/onnxtr-fast_base-arabic"
RECOGNIZER_REPO: Final = "madskills/onnxtr-parseq-arabic"
INSTALL_HINT: Final = "install the optional extra: uv sync --extra ocr-arabic"

_ARABIC_LETTER: Final = re.compile(r"[\u0621-\u064a\u0671-\u06d3]")
_ARABIC_INDIC_DIGIT: Final = re.compile(r"[٠-٩۰-۹]")
_WESTERN_DIGIT: Final = re.compile(r"[0-9]")
# The reference line: الرقم / الرقم: / رقم الخطاب, not الرقم الضريبي or الرقمي.
_REFERENCE_LINE: Final = re.compile(r"^\s*(?:ال)?رقم(?:\s+(?:الخطاب|المعامله|الصادر))?\s*[:؛.]?\s*")
_NOT_REFERENCE: Final = re.compile(r"ضريبي|هويه|اقامه|سجل|ايبان|جوال|هاتف|حساب")
_PREFIX_END: Final = re.compile(r"[0-9/\\\-]")
_ANY_DIGIT: Final = re.compile(r"[0-9٠-٩۰-۹]")
_LATIN: Final = re.compile(r"[A-Za-z]")
# A Latin identifier such as HR-2025-9561 or an IBAN: only Tesseract reads Latin.
_LATIN_ID: Final = re.compile(r"[A-Za-z]{1,5}[-/]?[0-9][0-9A-Za-z/\-]*")
# mawshor forcing Latin into Arabic-Indic digits leaves symbols among them (٥١$و-؟٥٠٦).
_GARBLED_DIGITS: Final = re.compile(r"[٠-٩].*[$&<>%?؟@#*]|[$&<>%?؟@#*].*[٠-٩]")
_WESTERN_RUN: Final = re.compile(r"[0-9A-Za-z/\-]{6,}")
_COMMA_AFTER_ARABIC: Final = re.compile(r"(?<=[\u0621-\u064a]),")
_HIJRI_SUFFIX: Final = re.compile(r"(?<=[0-9٠-٩])ه[دـ]?(?=\s|$)")
# mawshor reads the tanween in يوماً or علماً as a final alef madda: يومآ.
_TANWEEN_AS_MADDA: Final = re.compile(r"(?<=[\u0621-\u064a]{2})آ(?=[^\u0621-\u064a]*$)")
# Line alignment: a matched pair scores its similarity minus this, a skipped line -0.3.
_LINE_GAP: Final = -0.3


@dataclass(frozen=True, slots=True)
class Word:
    """One recognized word with its left edge on the page (0 is the left margin)."""

    text: str
    left: float


def order_line(words: Sequence[Word]) -> str:
    """Join one line's words in reading order.

    The detector returns boxes left to right. Arabic reads right to left, so the
    words are reversed, except that a run of words with no Arabic letter (digits,
    Latin, a number printed in groups) keeps its left-to-right order: that is how
    bidirectional text is displayed, and how the number was written.

    Example:
        >>> order_line([Word("٠٨٩٤٣", 0.5), Word("٣٧٨٤٠", 0.6), Word("الضريبي:", 0.8)])
        'الضريبي: ٠٨٩٤٣ ٣٧٨٤٠'
    """
    ordered: list[str] = []
    run: list[str] = []
    for word in sorted(words, key=lambda w: w.left, reverse=True):
        if _ARABIC_LETTER.search(word.text):
            ordered.extend(reversed(run))
            run = []
            ordered.append(word.text)
        else:
            run.append(word.text)
    ordered.extend(reversed(run))
    return " ".join(ordered)


def pick_transcription(tesseract_text: str, arabic_text: str) -> str:
    """Return the transcription from the engine reading this document's digits better.

    Tesseract reads Western digits, the Arabic models read Arabic-Indic digits. A
    page goes to the Arabic models when they found more Arabic-Indic digits than
    Tesseract found Western ones, and to Tesseract otherwise (ties included: it
    is the engine the rest of the pipeline was tuned on).
    """
    indic = len(_ARABIC_INDIC_DIGIT.findall(arabic_text))
    western = len(_WESTERN_DIGIT.findall(tesseract_text))
    return arabic_text if indic > western else tesseract_text


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(
        None, normalize_for_matching(a), normalize_for_matching(b), autojunk=False
    ).ratio()


def align_lines(first: Sequence[str], second: Sequence[str]) -> list[tuple[str | None, str | None]]:
    """Pair the two engines' lines in order; a line one engine missed pairs with ``None``.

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


def _pick_number(
    tesseract: Sequence[str], arabic: Sequence[str], digits_from_arabic: bool
) -> Sequence[str]:
    """Choose a stretch holding digits: the engine that reads this page's digit script."""
    if any(_LATIN_ID.fullmatch(w) for w in tesseract):
        return tesseract
    maw_garbled_latin = _GARBLED_DIGITS.search(" ".join(arabic)) and all(
        _WESTERN_RUN.fullmatch(w) for w in tesseract
    )
    return arabic if digits_from_arabic and not maw_garbled_latin else tesseract


def _pick_words(
    tesseract: Sequence[str], arabic: Sequence[str], digits_from_arabic: bool
) -> Sequence[str]:
    """Choose between the engines' readings of one stretch where they disagree."""
    t_text, a_text = " ".join(tesseract), " ".join(arabic)
    if (
        _ANY_DIGIT.search(t_text)
        or _ANY_DIGIT.search(a_text)
        or (any(_LATIN_ID.fullmatch(w) for w in tesseract))
    ):
        if not arabic and digits_from_arabic and not _ARABIC_LETTER.search(t_text):
            return ()  # Tesseract alone saw it: stray symbols on an Arabic-Indic page
        return _pick_number(tesseract, arabic, digits_from_arabic)
    if not tesseract or (not arabic and digits_from_arabic and not _ARABIC_LETTER.search(t_text)):
        return ()  # one engine's stray marks (a lone - or ') are noise more often than words
    if (
        arabic
        and _LATIN.search(t_text)
        and not _LATIN.search(a_text)
        and _ARABIC_LETTER.search(a_text)
    ):
        return arabic  # Tesseract read an Arabic word as Latin letters
    return tesseract


def _fuse_line(tesseract: str, arabic: str, digits_from_arabic: bool) -> str:
    t_words, a_words = tesseract.split(), arabic.split()
    matcher = SequenceMatcher(
        None,
        [normalize_for_matching(w) for w in t_words],
        [normalize_for_matching(w) for w in a_words],
        autojunk=False,
    )
    words: list[str] = []
    for op, t_start, t_end, a_start, a_end in matcher.get_opcodes():
        if op == "equal":
            words += t_words[t_start:t_end]
        else:
            words += _pick_words(t_words[t_start:t_end], a_words[a_start:a_end], digits_from_arabic)
    return " ".join(words)


def _tidy(line: str) -> str:
    """Fix the engines' systematic slips: Latin commas, the Hijri suffix, tanween as madda."""
    line = _COMMA_AFTER_ARABIC.sub("،", line)
    line = _HIJRI_SUFFIX.sub("هـ", line)
    return " ".join(_TANWEEN_AS_MADDA.sub("اً", word) for word in line.split())


def _fuse_page(tesseract: str, arabic: str) -> str:
    digits_from_arabic = pick_transcription(tesseract, arabic) == arabic
    t_lines = [line for line in tesseract.splitlines() if line.strip()]
    a_lines = [line for line in arabic.splitlines() if line.strip()]
    fused = [
        _fuse_line(t, a, digits_from_arabic) if t and a else t or a or ""
        for t, a in align_lines(t_lines, a_lines)
    ]
    return "\n".join(_tidy(line) for line in fused)


def fuse_transcriptions(tesseract_text: str, arabic_text: str) -> str:
    """Merge the two engines' readings of a document word by word.

    Lines are aligned, then words. Where the engines agree (after normalization)
    Tesseract's spelling is kept. Where they disagree, numbers come from the engine
    that reads this page's digit script (:func:`pick_transcription`), Latin
    identifiers from Tesseract, and Arabic words from Tesseract unless it read them
    as Latin letters. Pages are fused one by one; if the engines found a different
    number of pages, the better whole transcription is kept instead.

    Example:
        >>> fuse_transcriptions("التاريخ: 441/:0/:1١ه", "التاريخ: ١٤٤٦/٠٥/٠٦هد")
        'التاريخ: ١٤٤٦/٠٥/٠٦هـ'
    """
    t_pages, a_pages = tesseract_text.split("\f"), arabic_text.split("\f")
    if len(t_pages) != len(a_pages):
        return pick_transcription(tesseract_text, arabic_text)
    return "\n\f\n".join(_fuse_page(t, a) for t, a in zip(t_pages, a_pages, strict=True))


def reference_letters(text: str) -> str | None:
    """The letters that open the reference number (``م ع`` in ``الرقم: م ع/٣٥٧/٤٦``).

    Returns ``None`` when no reference line is found, and ``""`` when the reference
    opens with a digit. Spaces are dropped so that ``مع`` and ``م ع`` compare equal.
    """
    for raw in text.splitlines():
        line = normalize_for_matching(raw)
        match = _REFERENCE_LINE.match(line)
        if match is None or _NOT_REFERENCE.search(line[: match.end() + 12]):
            continue
        value = line[match.end() :]
        head = _PREFIX_END.split(value, maxsplit=1)[0]
        return "".join(ch for ch in head if ch.isalpha())
    return None


def reference_disagreement(first: str, second: str) -> str | None:
    """Describe a disagreement on the reference number's letters, or ``None``.

    Only letters both engines read are compared: an engine that saw none (a digit
    first, or a garbled line) gives no evidence either way.
    """
    a, b = reference_letters(first), reference_letters(second)
    if not a or not b or a == b:
        return None
    return f"OCR engines read different letters in the reference number: {a!r} and {b!r}"


def _page_images(document: LoadedDocument) -> Any:
    """Decode a PDF or image into the page arrays OnnxTR expects."""
    try:
        from onnxtr.io import DocumentFile  # noqa: PLC0415 - optional dependency
    except ImportError as exc:
        raise OcrError(INSTALL_HINT) from exc
    if document.kind is SourceKind.PDF:
        return DocumentFile.from_pdf(document.data)
    return DocumentFile.from_images(document.data)


class OnnxArabicOcr:
    """Arabic text detection and recognition with mawshor's OnnxTR models, on CPU."""

    def __init__(self, detector: str = DETECTOR_REPO, recognizer: str = RECOGNIZER_REPO) -> None:
        """Use the given Hugging Face model repos; models load on first use."""
        self.detector = detector
        self.recognizer = recognizer
        self._predictor: OCRPredictor | None = None

    @property
    def name(self) -> str:
        """Engine label."""
        return "onnxtr-arabic"

    @staticmethod
    def available() -> bool:
        """True if the optional ``ocr-arabic`` extra is installed."""
        try:
            import onnxtr  # noqa: F401, PLC0415 - optional dependency probe
        except ImportError:
            return False
        return True

    def _load(self) -> OCRPredictor:
        if self._predictor is None:
            try:
                from onnxtr.models import from_hub, ocr_predictor  # noqa: PLC0415 - optional
            except ImportError as exc:
                raise OcrError(INSTALL_HINT) from exc
            self._predictor = ocr_predictor(
                det_arch=from_hub(self.detector), reco_arch=from_hub(self.recognizer)
            )
        return self._predictor

    def transcribe(self, document: LoadedDocument) -> OcrResult:
        """Read every page and return its lines in reading order.

        Raises:
            OcrError: If the document is text or the optional extra is missing.
        """
        if document.kind is SourceKind.TEXT:
            msg = f"{document.name}: text documents do not need OCR"
            raise OcrError(msg)
        predictor = self._load()
        started = time.perf_counter()
        result = predictor(_page_images(document))
        texts = [
            "\n".join(
                order_line([Word(w.value, w.geometry[0][0]) for w in line.words])
                for block in page.blocks
                for line in block.lines
            )
            for page in result.pages
        ]
        latency_ms = (time.perf_counter() - started) * 1000
        return OcrResult("\n\f\n".join(texts), self.name, Usage(), latency_ms)


class RoutedOcr:
    """Tesseract and the Arabic models on every scan, merged word by word."""

    def __init__(self, tesseract: OcrEngine | None = None, arabic: OcrEngine | None = None) -> None:
        """Use the given engines; defaults to Tesseract (ara+eng) and :class:`OnnxArabicOcr`."""
        self.tesseract = tesseract or TesseractOcr()
        self.arabic = arabic or OnnxArabicOcr()

    @property
    def name(self) -> str:
        """Engine label."""
        return f"routed-{self.tesseract.name}+{self.arabic.name}"

    def transcribe(self, document: LoadedDocument) -> OcrResult:
        """Run both engines, merge their words, flag disagreements on the reference.

        Raises:
            OcrError: If either engine fails.
        """
        first = self.tesseract.transcribe(document)
        second = self.arabic.transcribe(document)
        text = fuse_transcriptions(first.text, second.text)
        warning = reference_disagreement(first.text, second.text)
        return OcrResult(
            text,
            self.name,
            Usage(),
            first.latency_ms + second.latency_ms,
            warnings=(warning,) if warning else (),
        )
