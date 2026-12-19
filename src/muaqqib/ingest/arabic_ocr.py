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
  error rate of keeping one engine's text per page (4.1% to 2.0%). Three extra
  Tesseract runs (English only, Arabic only, and an enlarged copy) then repair
  its known slips (:func:`fuse_readings`, :mod:`muaqqib.ingest.ocr_repair`).
  Where both engines read the reference number's letters and they disagree, it
  says so in :attr:`OcrResult.warnings`, and validation sends the document to a
  person: mawshor can misread ``م ع`` as ``ح ع`` with 98% confidence, which no
  checksum or grounding test catches.
"""

from __future__ import annotations

import io
import json
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from muaqqib.arabic.normalize import normalize_for_matching
from muaqqib.ingest.loader import LoadedDocument, SourceKind, load_bytes
from muaqqib.ingest.ocr import OcrEngine, OcrError, OcrResult, TesseractOcr
from muaqqib.ingest.ocr_lexicon import correct_text, restore_listed_words
from muaqqib.ingest.ocr_repair import (
    align_lines,
    repair_ibans,
    restore_arabic_letters,
    restore_latin_identifiers,
    restore_reference_prefix,
    restore_split_dates,
    vote_second_reading,
)
from muaqqib.llm import Usage

if TYPE_CHECKING:
    from onnxtr.models.predictor.predictor import OCRPredictor

DETECTOR_REPO: Final = "madskills/onnxtr-fast_base-arabic"
RECOGNIZER_REPO: Final = "madskills/onnxtr-parseq-arabic"
ENLARGED_WIDTH: Final = 1600
"""Pixel width of the page copy for the second Tesseract reading (A4 at about 190 dpi)."""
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
_LEADING_MARK: Final = re.compile(r"^[.:،؛,](?=[\u0621-\u064a])")
# A lone digit from the Arabic models where Tesseract read a letter. Letters Tesseract
# itself puts in place of digits (ا for ١, ه for ٥, و for ٩) are not trusted over it.
_LONE_DIGIT: Final = re.compile(r"[٠-٩][.:]?")
_DIGIT_LIKE_LETTERS: Final = frozenset("اأإآهو")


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


def _pick_pair(tesseract: str, arabic: str, digits_from_arabic: bool) -> Sequence[str]:
    """Choose between two words the engines read in the same place."""
    if (
        _ARABIC_LETTER.fullmatch(tesseract)
        and tesseract not in _DIGIT_LIKE_LETTERS
        and _LONE_DIGIT.fullmatch(arabic)
    ):
        return (tesseract,)  # a letter the Arabic models took for a digit (م read as ٣)
    return _pick_words((tesseract,), (arabic,), digits_from_arabic)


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
        t_part, a_part = t_words[t_start:t_end], a_words[a_start:a_end]
        if op == "equal":
            words += t_part
        elif op == "replace" and len(t_part) == len(a_part):
            # Same number of words on both sides: decide word by word, so that in
            # "م ع/7؟//ا0؟" against "ح ع/٣٥٧/٤٦" the letter and the number are judged apart.
            for t_word, a_word in zip(t_part, a_part, strict=True):
                words += _pick_pair(t_word, a_word, digits_from_arabic)
        else:
            words += _pick_words(t_part, a_part, digits_from_arabic)
    return " ".join(words)


def _tidy(line: str) -> str:
    """Fix the engines' systematic slips: Latin commas, the Hijri suffix, tanween as madda.

    Also drops a stray mark glued to the front of an Arabic word (``.ع/٣٥٧``).
    """
    line = _COMMA_AFTER_ARABIC.sub("،", line)
    line = _HIJRI_SUFFIX.sub("هـ", line)
    return " ".join(
        _LEADING_MARK.sub("", _TANWEEN_AS_MADDA.sub("اً", word)) for word in line.split()
    )


def _fuse_page(tesseract: str, arabic: str) -> str:
    digits_from_arabic = pick_transcription(tesseract, arabic) == arabic
    t_lines = [line for line in tesseract.splitlines() if line.strip()]
    a_lines = [line for line in arabic.splitlines() if line.strip()]
    fused = [
        _fuse_line(t, a, digits_from_arabic) if t and a else t or a or ""
        for t, a in align_lines(t_lines, a_lines)
    ]
    return "\n".join(_tidy(line) for line in fused)


@dataclass(frozen=True, slots=True)
class Readings:
    """Every engine's transcription of one document; the extra Tesseract runs may be empty."""

    tesseract: str
    """Tesseract with ``ara+eng``: the base of the merge."""
    arabic: str
    """The Arabic models (:class:`OnnxArabicOcr`)."""
    english: str = ""
    """Tesseract with ``eng`` only: reads Latin identifiers and IBANs."""
    arabic_only: str = ""
    """Tesseract with ``ara`` only: reads Arabic letters it would otherwise turn Latin."""
    enlarged: str = ""
    """Tesseract with ``ara+eng`` on an enlarged copy of the page."""


def _pages(text: str, count: int) -> list[str]:
    """Split a helper reading into pages; one that found another page count is dropped."""
    pages = text.split("\f") if text else []
    return pages if len(pages) == count else [""] * count


def _fuse_all(tesseract: str, arabic: str, english: str, arabic_only: str, enlarged: str) -> str:
    base = vote_second_reading(tesseract, enlarged, arabic) if enlarged.strip() else tesseract
    if english.strip():
        base = restore_latin_identifiers(base, english)
    fused = _fuse_page(base, arabic)
    if english.strip():
        fused = restore_latin_identifiers(fused, english)
    fused = repair_ibans(fused, [r for r in (english, tesseract) if r.strip()])
    if arabic_only.strip():
        fused = restore_arabic_letters(fused, arabic_only)
    fused = restore_reference_prefix(
        fused, [r for r in (arabic_only, enlarged, tesseract) if r.strip()]
    )
    return correct_text(fused)


def fuse_readings(readings: Readings) -> str:
    """Merge every reading of a document into one transcription.

    The two main engines are merged by :func:`fuse_transcriptions`. Around that, the
    extra Tesseract runs repair its known slips (:mod:`muaqqib.ingest.ocr_repair`):
    the enlarged reading votes on Tesseract's words, the English reading restores
    Latin identifiers, IBANs are rebuilt only when the mod-97 check passes, and the
    Arabic-only reading restores letters read as Latin symbols, and dots lost on
    common administrative words are put back from a word list
    (:mod:`muaqqib.ingest.ocr_lexicon`). Pages are merged
    one by one; if the main engines found a different number of pages, the better
    whole transcription is kept instead.

    On 300 held-out synthetic scans this took the rules pipeline's micro F1 from
    79.2% to 86.3% and the character error rate from 3.0% to 2.1%.
    """
    t_pages, a_pages = readings.tesseract.split("\f"), readings.arabic.split("\f")
    if len(t_pages) != len(a_pages):
        return pick_transcription(readings.tesseract, readings.arabic)
    count = len(t_pages)
    helpers = zip(
        _pages(readings.english, count),
        _pages(readings.arabic_only, count),
        _pages(readings.enlarged, count),
        strict=True,
    )
    return "\n\f\n".join(
        _fuse_all(t, a, english, arabic_only, enlarged).strip("\n")
        for (t, a), (english, arabic_only, enlarged) in zip(
            zip(t_pages, a_pages, strict=True), helpers, strict=True
        )
    )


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
    return fuse_readings(Readings(tesseract_text, arabic_text))


def fine_tuned_text(fine_tuned: str, tesseract: str, arabic_enlarged: str = "") -> str:
    """The main text when a fine-tuned Arabic recognizer read the page.

    The fine-tuned reading is kept as it is, numbers and references included,
    with three repairs. A date whose halves it put in the wrong order is rebuilt
    from Tesseract's or the original Arabic models' (``arabic_enlarged``) reading
    of the same digits (:func:`muaqqib.ingest.ocr_repair.restore_split_dates`).
    Common administrative words it garbled are taken from Tesseract
    (:func:`muaqqib.ingest.ocr_lexicon.restore_listed_words`), and dots lost on
    listed words are put back (:func:`muaqqib.ingest.ocr_lexicon.correct_text`).
    Pages are repaired one by one; if the engines found a different number of
    pages, only the dot repair runs.

    Merging this reading word by word with Tesseract, as :func:`fuse_readings`
    does for the original models, made it worse: Tesseract now spells Arabic words
    worse than the reading it would replace.

    Example:
        >>> fine_tuned_text("خلال خمسة عشر ريوماً من تاريخه", "خلال خمسة عشر يوماً من تاريخه")
        'خلال خمسة عشر يوماً من تاريخه'
    """
    f_pages, t_pages = fine_tuned.split("\f"), tesseract.split("\f")
    if len(f_pages) != len(t_pages):
        return correct_text(fine_tuned)
    helpers = _pages(arabic_enlarged, len(f_pages))
    return "\n\f\n".join(
        correct_text(restore_listed_words(restore_split_dates(f, [t, a]), t)).strip("\n")
        for f, t, a in zip(f_pages, t_pages, helpers, strict=True)
    )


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


def _load_recognizer(recognizer: str) -> Any:
    """An OnnxTR recognizer from a Hugging Face repo id or a local model folder.

    A folder must hold ``model.onnx`` and the ``config.json`` written with it (the
    layout of an OnnxTR Hugging Face repo).
    """
    from onnxtr.models import from_hub, recognition  # noqa: PLC0415 - optional dependency

    folder = Path(recognizer)
    if not folder.is_dir():
        return from_hub(recognizer)
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        build = getattr(recognition, config["arch"])
        model = build(
            str(folder / "model.onnx"), input_shape=config["input_shape"], vocab=config["vocab"]
        )
    except (OSError, KeyError, AttributeError, ValueError) as exc:
        msg = f"{recognizer}: not an OnnxTR recognizer folder (model.onnx + config.json): {exc}"
        raise OcrError(msg) from exc
    return model


class OnnxArabicOcr:
    """Arabic text detection and recognition with mawshor's OnnxTR models, on CPU."""

    def __init__(self, detector: str = DETECTOR_REPO, recognizer: str = RECOGNIZER_REPO) -> None:
        """Use the given models; they load on first use.

        ``recognizer`` is a Hugging Face repo id or a local folder holding
        ``model.onnx`` and its ``config.json``, such as the fine-tuned recognizer.
        """
        self.detector = detector
        self.recognizer = recognizer
        self._predictor: OCRPredictor | None = None

    @property
    def name(self) -> str:
        """Engine label."""
        return "onnxtr-arabic" if self.recognizer == RECOGNIZER_REPO else "onnxtr-arabic-ft"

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
                det_arch=from_hub(self.detector), reco_arch=_load_recognizer(self.recognizer)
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


def enlarge(document: LoadedDocument, width: int) -> LoadedDocument | None:
    """A greyscale copy of an image scaled up to ``width`` pixels, or ``None``.

    ``None`` for PDFs (Tesseract already renders them at 300 dpi), for images at
    least that wide, images Pillow cannot decode, and when Pillow (part of the
    ``ocr-arabic`` extra) is missing.
    """
    if document.kind is not SourceKind.IMAGE:
        return None
    try:
        from PIL import Image  # noqa: PLC0415 - optional dependency, via onnxtr
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(document.data)) as image:
            if image.width >= width:
                return None
            height = round(image.height * width / image.width)
            larger = image.convert("L").resize((width, height), Image.Resampling.LANCZOS)
    except OSError:  # Pillow cannot decode it; Tesseract will say so on the main run
        return None
    out = io.BytesIO()
    larger.save(out, format="PNG")
    return load_bytes(out.getvalue(), f"{document.name}@{width}px")


_HELPERS: Final = ("arabic_only", "enlarged", "english", "arabic_enlarged")
"""The extra readings kept for the agreement check, in a fixed order."""


class RoutedOcr:
    """Tesseract and the Arabic models on every scan, merged word by word.

    Three more Tesseract runs feed :func:`fuse_readings`: English only, Arabic only,
    and the page enlarged to :data:`ENLARGED_WIDTH` pixels. They run in parallel
    with the Arabic models. ``RoutedOcr()`` uses all of them. Engines passed in
    replace the defaults, and when ``tesseract`` is passed, only the helpers that
    are also passed run (``enlarge_to=None`` turns the enlarged reading off).

    The Arabic models also read the enlarged copy (``second_arabic=False`` turns it
    off). That reading is not merged: it is the only second opinion on Arabic-Indic
    digits, which Tesseract cannot read, and it goes into :attr:`OcrResult.readings`
    for the agreement check (:mod:`muaqqib.guardrails.ocr_agreement`).

    With ``fine_tuned`` (an :class:`OnnxArabicOcr` running a recognizer fine-tuned
    on Arabic letters), that reading becomes the main text instead of the merge
    (:func:`fine_tuned_text`), and the original Arabic models read only the
    enlarged copy, as the independent second opinion on Arabic-Indic digits. Every
    reading still goes to the agreement check and the injection scan.
    """

    def __init__(  # noqa: PLR0913 - keyword-only engine options
        self,
        tesseract: OcrEngine | None = None,
        arabic: OcrEngine | None = None,
        *,
        english: OcrEngine | None = None,
        arabic_only: OcrEngine | None = None,
        enlarge_to: int | None = ENLARGED_WIDTH,
        second_arabic: bool = True,
        fine_tuned: OcrEngine | None = None,
    ) -> None:
        """Use the given engines; see the class docstring for the defaults."""
        if tesseract is None:
            english = english or TesseractOcr("eng")
            arabic_only = arabic_only or TesseractOcr("ara")
        self.tesseract = tesseract or TesseractOcr()
        self.arabic = arabic or OnnxArabicOcr()
        self.english = english
        self.arabic_only = arabic_only
        self.enlarge_to = enlarge_to
        self.second_arabic = second_arabic
        self.fine_tuned = fine_tuned

    @property
    def name(self) -> str:
        """Engine label."""
        main = self.fine_tuned or self.arabic
        return f"routed-{self.tesseract.name}+{main.name}"

    def transcribe(self, document: LoadedDocument) -> OcrResult:
        """Run every engine, merge their words, flag disagreements on the reference.

        Raises:
            OcrError: If any engine fails.
        """
        started = time.perf_counter()
        larger = enlarge(document, self.enlarge_to) if self.enlarge_to else None
        jobs: dict[str, tuple[OcrEngine, LoadedDocument]] = {
            "tesseract": (self.tesseract, document)
        }
        if self.english is not None:
            jobs["english"] = (self.english, document)
        if self.arabic_only is not None:
            jobs["arabic_only"] = (self.arabic_only, document)
        if larger is not None:
            jobs["enlarged"] = (self.tesseract, larger)
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = {
                key: pool.submit(engine.transcribe, doc) for key, (engine, doc) in jobs.items()
            }
            main = self.fine_tuned or self.arabic
            second = main.transcribe(document)
            if larger is not None and self.second_arabic:
                futures["arabic_enlarged"] = pool.submit(self.arabic.transcribe, larger)
            texts = {key: future.result().text for key, future in futures.items()}
        first = texts["tesseract"]
        if self.fine_tuned is not None:
            text = fine_tuned_text(second.text, first, texts.get("arabic_enlarged", ""))
        else:
            text = fuse_readings(
                Readings(
                    first,
                    second.text,
                    english=texts.get("english", ""),
                    arabic_only=texts.get("arabic_only", ""),
                    enlarged=texts.get("enlarged", ""),
                )
            )
        warning = reference_disagreement(first, second.text)
        return OcrResult(
            text,
            self.name,
            Usage(),
            (time.perf_counter() - started) * 1000,
            warnings=(warning,) if warning else (),
            readings=tuple(
                r for r in (first, second.text, *(texts.get(k, "") for k in _HELPERS)) if r.strip()
            ),
        )
