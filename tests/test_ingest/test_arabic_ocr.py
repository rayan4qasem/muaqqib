"""Arabic OCR routing (README section 5.7).

The transcriptions are real Tesseract and mawshor output from the scanned evals:
scn-001 (Arabic-Indic digits, reference letters misread by mawshor) and scn-011
(Western digits, which mawshor mangles). No test loads a model.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from muaqqib.ingest.arabic_ocr import (
    ENLARGED_WIDTH,
    INSTALL_HINT,
    OnnxArabicOcr,
    Readings,
    RoutedOcr,
    Word,
    _load_recognizer,
    enlarge,
    fine_tuned_text,
    fuse_readings,
    fuse_transcriptions,
    order_line,
    pick_transcription,
    reference_disagreement,
    reference_letters,
)
from muaqqib.ingest.loader import LoadedDocument, load_bytes
from muaqqib.ingest.ocr import OcrError, OcrResult
from muaqqib.ingest.ocr_repair import align_lines
from muaqqib.llm import Usage

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

TESSERACT_001 = "الإدارة العامة للتراخيص التجارية\nالرقم: م ع/7؟//ا0؟\nالموافق: ١1/7-/70١ام"
ARABIC_001 = "الإدارة العامة للتراخيص التجارية\nالرقم: ح ع/٣٥٧/٤٦\nالتاريخ: ١٤٤٦/٠٧/٢١ه"
TESSERACT_011 = "الرقم: م ع/6761/47\nالتاريخ: 1447/07/15ه"
ARABIC_011 = "الرقم: مع//١/٩٦/ه\nالتاريخ: ٩٩٨٦/٥٦/١٤ه"


def test_words_read_right_to_left_but_numbers_keep_their_order() -> None:
    # 370450378408943 printed in groups: the first group is the leftmost.
    line = [
        Word("٣٧٠٤٥", 0.30),
        Word("٠٣٧٨٤", 0.42),
        Word("٠٨٩٤٣", 0.54),
        Word("الضريبي:", 0.70),
        Word("الرقم", 0.85),
    ]
    assert order_line(line) == "الرقم الضريبي: ٣٧٠٤٥ ٠٣٧٨٤ ٠٨٩٤٣"


def test_latin_run_between_arabic_words_stays_left_to_right() -> None:
    line = [Word("المحترم", 0.1), Word("2025", 0.4), Word("HR", 0.3), Word("الرقم:", 0.8)]
    assert order_line(line) == "الرقم: HR 2025 المحترم"
    assert order_line([]) == ""


def test_arabic_indic_page_goes_to_the_arabic_models() -> None:
    assert pick_transcription(TESSERACT_001, ARABIC_001) == ARABIC_001


def test_western_digit_page_stays_with_tesseract() -> None:
    assert pick_transcription(TESSERACT_011, ARABIC_011) == TESSERACT_011
    assert pick_transcription("بدون أرقام", "بدون أرقام أيضاً") == "بدون أرقام"


@pytest.mark.parametrize(
    ("text", "letters"),
    [
        (ARABIC_001, "حع"),
        (TESSERACT_001, "مع"),
        (TESSERACT_011, "مع"),
        ("الرقم: ت/٤٦/٢٦٤٧", "ت"),
        ("الرقم: HR-2025-9561", "HR"),
        ("الرقم: ٣٦٦٦٩٣", ""),
        # Other numbered fields are not the reference.
        ("الرقم الضريبي: 370450378408943\nرقم الهوية: 1509771091", None),
        ("الإدارة العامة للتحول الرقمي", None),
    ],
)
def test_reference_letters(text: str, letters: str | None) -> None:
    assert reference_letters(text) == letters


def test_disagreement_needs_letters_from_both_engines() -> None:
    warning = reference_disagreement(TESSERACT_001, ARABIC_001)
    assert warning is not None
    assert "'مع'" in warning
    assert "'حع'" in warning
    assert reference_disagreement(TESSERACT_011, ARABIC_011) is None
    assert reference_disagreement("الرقم: م ع/٢٥٥٤", "الرقم: ٣٦٦٦٩٣") is None


# Real scn-002 output: Tesseract spells the words, mawshor reads the Arabic-Indic digits.
TESSERACT_002 = """الموضوع: استكمال بيانات التسجيل الضريبي

السلام عليكم ورحمة الله وبركاته, وبعد:

نقص بعض المتطلبات, وعليه Jab تزويدنا بالمستندات التالية خلال Legs (Vo) من تاريخه:

-١ شهادة الآيبان معتمدة من البنك"""
ARABIC_002 = """الموضوع: أستكمال بيانات التسجيبل الضريبي
السلام علبيكم ورحمة ألله وبركاته، وبعد:
نقص بعض المتطلبات، وعليه نأمل تزويدنا بالمستندات التالية خلال (١٥) يومآ من تاريخه:
١- شهادة الآيبان معتمدة صن البنك"""


def test_fusion_takes_words_from_tesseract_and_digits_from_the_arabic_models() -> None:
    assert fuse_transcriptions(TESSERACT_002, ARABIC_002).splitlines() == [
        "الموضوع: استكمال بيانات التسجيل الضريبي",
        "السلام عليكم ورحمة الله وبركاته، وبعد:",
        "نقص بعض المتطلبات، وعليه نأمل تزويدنا بالمستندات التالية خلال (١٥) يوماً من تاريخه:",
        "١- شهادة الآيبان معتمدة من البنك",
    ]


def test_fusion_keeps_western_digits_from_tesseract() -> None:
    assert fuse_transcriptions(TESSERACT_011, ARABIC_011) == (
        "الرقم: م ع/6761/47\nالتاريخ: 1447/07/15هـ"
    )


def test_fusion_keeps_latin_identifiers_from_tesseract() -> None:
    fused = fuse_transcriptions(
        "رقم الآيبان: SA9620044086598344143617\nالتاريخ: :/1421//:1ه",
        "رقم الآيبان: ٩٥٤٤٩٩٥٩٥٥٥٩و٨٩٩٩٩٩٩و$٩٩٨٨٩وكهما\nالتاريخ: ١٤٤٧/٠١/٠٣ه",
    )
    assert fused == "رقم الآيبان: SA9620044086598344143617\nالتاريخ: ١٤٤٧/٠١/٠٣هـ"


def test_fusion_with_different_page_counts_keeps_the_better_transcription() -> None:
    two_pages = TESSERACT_011 + "\n\f\n" + TESSERACT_011
    assert fuse_transcriptions(two_pages, ARABIC_011) == two_pages


def test_lines_one_engine_missed_pair_with_nothing() -> None:
    pairs = align_lines(
        ["المملكة العربية السعودية", "إدارة الرخص الإنشائية", "الرقم: ت/47/7140"],
        ["المملكة العربية السعودية", "الرقم: ت/٤٦/٢٦٤٧"],
    )
    assert pairs == [
        ("المملكة العربية السعودية", "المملكة العربية السعودية"),
        ("إدارة الرخص الإنشائية", None),
        ("الرقم: ت/47/7140", "الرقم: ت/٤٦/٢٦٤٧"),
    ]


@dataclass
class _Fixed:
    name: str
    text: str

    def transcribe(self, document: LoadedDocument) -> OcrResult:
        return OcrResult(self.text, self.name, Usage(), 100.0)


def test_router_keeps_the_better_page_and_reports_the_disagreement() -> None:
    engine = RoutedOcr(_Fixed("tesseract", TESSERACT_001), _Fixed("arabic", ARABIC_001))
    result = engine.transcribe(load_bytes(PNG, "scan.png"))
    assert result.text == fuse_transcriptions(TESSERACT_001, ARABIC_001)
    assert result.engine == "routed-tesseract+arabic"
    assert result.latency_ms >= 0.0
    assert len(result.warnings) == 1


def test_router_without_disagreement_has_no_warnings() -> None:
    engine = RoutedOcr(_Fixed("tesseract", TESSERACT_011), _Fixed("arabic", ARABIC_011))
    result = engine.transcribe(load_bytes(PNG, "scan.png"))
    assert result.text == fuse_transcriptions(TESSERACT_011, ARABIC_011)
    assert result.warnings == ()


def test_router_defaults_to_tesseract_and_the_arabic_models() -> None:
    engine = RoutedOcr()
    assert engine.name == "routed-tesseract-ara+eng+onnxtr-arabic"
    assert engine.english is not None
    assert engine.english.name == "tesseract-eng"
    assert engine.arabic_only is not None
    assert engine.arabic_only.name == "tesseract-ara"
    assert engine.enlarge_to == ENLARGED_WIDTH


def test_router_with_its_own_tesseract_runs_only_the_helpers_it_was_given() -> None:
    engine = RoutedOcr(_Fixed("tesseract", TESSERACT_011), _Fixed("arabic", ARABIC_011))
    assert engine.english is None
    assert engine.arabic_only is None


@dataclass
class _Recording:
    name: str
    text: str
    seen: list[str]

    def transcribe(self, document: LoadedDocument) -> OcrResult:
        self.seen.append(document.name)
        return OcrResult(self.text, self.name, Usage(), 1.0)


def _png(width: int, height: int) -> bytes:
    image_module = pytest.importorskip("PIL.Image")
    import io

    out = io.BytesIO()
    image_module.new("RGB", (width, height), "white").save(out, format="PNG")
    return out.getvalue()


def test_router_feeds_every_reading_into_the_merge() -> None:
    seen: list[str] = []
    tesseract = _Recording("tesseract", "الرقم: 18-2025-9593", seen)
    english = _Recording("english", "HR-2025-9593 :03,II", seen)
    arabic_only = _Recording("arabic-only", "الرقم: 8-2025-9593", seen)
    engine = RoutedOcr(
        tesseract,
        _Fixed("arabic", "الرقم: ووكو-؟٥٠٠-٩٩"),
        english=english,
        arabic_only=arabic_only,
        enlarge_to=800,
    )
    result = engine.transcribe(load_bytes(_png(400, 560), "scan.png"))
    assert result.text == "الرقم: HR-2025-9593"
    assert sorted(seen) == ["scan.png", "scan.png", "scan.png", "scan.png@800px"]
    assert result.readings == (
        "الرقم: 18-2025-9593",
        "الرقم: ووكو-؟٥٠٠-٩٩",
        "الرقم: 8-2025-9593",
        "الرقم: 18-2025-9593",
        "HR-2025-9593 :03,II",
        "الرقم: ووكو-؟٥٠٠-٩٩",
    )


def test_router_reads_the_enlarged_page_with_the_arabic_models_too() -> None:
    seen: list[str] = []
    arabic = _Recording("arabic", "التاريخ: ١٤٤٧/٠١/٠٣هـ", seen)
    tesseract = _Fixed("tesseract", "التاريخ: 441/:0/:1١ه")
    engine = RoutedOcr(tesseract, arabic, enlarge_to=800)
    result = engine.transcribe(load_bytes(_png(400, 560), "scan.png"))
    assert sorted(seen) == ["scan.png", "scan.png@800px"]
    assert len(result.readings) == 4
    seen.clear()
    single = RoutedOcr(tesseract, arabic, enlarge_to=800, second_arabic=False)
    assert len(single.transcribe(load_bytes(_png(400, 560), "scan.png")).readings) == 3
    assert seen == ["scan.png"]


def test_enlarge_scales_narrow_images_to_the_width() -> None:
    image_module = pytest.importorskip("PIL.Image")
    import io

    larger = enlarge(load_bytes(_png(400, 560), "scan.png"), 800)
    assert larger is not None
    with image_module.open(io.BytesIO(larger.data)) as image:
        assert image.size == (800, 1120)
        assert image.mode == "L"


def test_enlarge_skips_wide_images_pdfs_and_undecodable_data() -> None:
    assert enlarge(load_bytes(_png(1700, 2400), "scan.png"), ENLARGED_WIDTH) is None
    assert enlarge(load_bytes(b"%PDF-1.7\n%fake", "letter.pdf"), ENLARGED_WIDTH) is None
    assert enlarge(load_bytes(PNG, "scan.png"), ENLARGED_WIDTH) is None


def test_enlarge_without_pillow_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_pil(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("PIL"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pil)
    assert enlarge(load_bytes(PNG, "scan.png"), ENLARGED_WIDTH) is None


def test_fusion_judges_the_reference_letter_and_number_apart() -> None:
    # scn-001: mawshor reads م as ح, Tesseract mangles the Arabic-Indic digits.
    assert fuse_transcriptions(TESSERACT_001, ARABIC_001).splitlines()[1] == "الرقم: م ع/٣٥٧/٤٦"


def test_fusion_keeps_a_letter_the_arabic_models_read_as_a_digit() -> None:
    fused = fuse_transcriptions("الرقم: م ع/47/لاه؟", "الرقم: ٣ .ع/٣٥٧/٤٦")
    assert fused == "الرقم: م ع/٣٥٧/٤٦"


def test_fusion_does_not_trust_tesseract_letters_that_stand_for_digits() -> None:
    # Tesseract writes ١ as ا: the Arabic models' digit wins.
    assert fuse_transcriptions("خلال ا يوم", "خلال ١ يوم") == "خلال ١ يوم"


def test_readings_with_only_the_main_engines_match_two_engine_fusion() -> None:
    assert fuse_readings(Readings(TESSERACT_002, ARABIC_002)) == fuse_transcriptions(
        TESSERACT_002, ARABIC_002
    )


def _page(*lines: list[tuple[str, float]]) -> SimpleNamespace:
    words = [
        SimpleNamespace(lines=[SimpleNamespace(words=[_word(t, x) for t, x in line])])
        for line in lines
    ]
    return SimpleNamespace(blocks=words)


def _word(text: str, left: float) -> SimpleNamespace:
    return SimpleNamespace(value=text, geometry=((left, 0.1), (left + 0.1, 0.12)))


def test_arabic_engine_orders_each_line(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = [
        _page([("السعودية", 0.3), ("العربية", 0.5), ("المملكة", 0.7)]),
        _page([("ع/٣٥٧/٤٦", 0.4), ("م", 0.55), ("الرقم:", 0.7)]),
    ]
    seen: list[Any] = []

    def predictor(images: Any) -> SimpleNamespace:
        seen.append(images)
        return SimpleNamespace(pages=pages)

    monkeypatch.setattr("muaqqib.ingest.arabic_ocr._page_images", lambda doc: ["page"])
    engine = OnnxArabicOcr()
    monkeypatch.setattr(engine, "_predictor", predictor)
    result = engine.transcribe(load_bytes(PNG, "scan.png"))
    assert result.text == "المملكة العربية السعودية\n\f\nالرقم: م ع/٣٥٧/٤٦"
    assert result.engine == "onnxtr-arabic"
    assert seen == [["page"]]


def test_arabic_engine_rejects_text() -> None:
    with pytest.raises(OcrError, match="do not need OCR"):
        OnnxArabicOcr().transcribe(load_bytes("الرقم: ٤٧".encode(), "letter.txt"))


def test_missing_extra_is_a_clear_ocr_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_onnxtr(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("onnxtr"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_onnxtr)
    assert not OnnxArabicOcr.available()
    with pytest.raises(OcrError, match="ocr-arabic"):
        OnnxArabicOcr().transcribe(load_bytes(PNG, "scan.png"))
    from muaqqib.ingest.arabic_ocr import _page_images

    with pytest.raises(OcrError) as caught:
        _page_images(load_bytes(PNG, "scan.png"))
    assert str(caught.value) == INSTALL_HINT


FINE_TUNED_PAGE = (
    "التاريخ: ١٤٤٧/٠٢/٣٠هـ\n"
    "الموضوع: استيفاء ملاحظات طلب الرخصة الإنشانية\n"
    "خلال خمسة عشر ريوماً من تاريخه:"
)
TESSERACT_PAGE = (
    "التاريخ: ‎-BIEAW/ Hf s\n"
    "الموضوع: استيفاء ملاحظات طلب الرخصة الإنشائية\n"
    "خلال خمسة عشر يوماً من تاريخه:"
)
REPAIRED_PAGE = (
    "التاريخ: ١٤٤٧/٠٢/٣٠هـ\n"
    "الموضوع: استيفاء ملاحظات طلب الرخصة الإنشائية\n"
    "خلال خمسة عشر يوماً من تاريخه:"
)


def test_fine_tuned_text_keeps_its_numbers_and_takes_listed_words_from_tesseract() -> None:
    assert fine_tuned_text(FINE_TUNED_PAGE, TESSERACT_PAGE) == REPAIRED_PAGE


def test_fine_tuned_text_repairs_page_by_page() -> None:
    two = fine_tuned_text(
        f"{FINE_TUNED_PAGE}\f{FINE_TUNED_PAGE}", f"{TESSERACT_PAGE}\f{TESSERACT_PAGE}"
    )
    assert two == f"{REPAIRED_PAGE}\n\f\n{REPAIRED_PAGE}"
    # Tesseract found one page fewer: only the word list's dot repair runs
    alone = fine_tuned_text(f"{FINE_TUNED_PAGE}\f{FINE_TUNED_PAGE}", TESSERACT_PAGE)
    assert "الإنشائية" in alone
    assert "ريوماً" in alone


def test_router_with_a_fine_tuned_reader_uses_its_text_and_keeps_every_reading() -> None:
    seen: list[str] = []
    original = _Recording("arabic", "التاريخ: ١٤٤٧/٠٢/٣٠ه", seen)
    fine_tuned = _Recording("arabic-ft", FINE_TUNED_PAGE, seen)
    engine = RoutedOcr(
        _Fixed("tesseract", TESSERACT_PAGE), original, enlarge_to=800, fine_tuned=fine_tuned
    )
    assert engine.name == "routed-tesseract+arabic-ft"
    result = engine.transcribe(load_bytes(_png(400, 560), "scan.png"))
    assert result.text == REPAIRED_PAGE
    # the fine-tuned model reads the page, the original models only the enlarged copy
    assert sorted(seen) == ["scan.png", "scan.png@800px"]
    assert result.readings == (
        TESSERACT_PAGE,
        FINE_TUNED_PAGE,
        TESSERACT_PAGE,
        "التاريخ: ١٤٤٧/٠٢/٣٠ه",
    )


def test_router_with_a_fine_tuned_reader_still_reports_reference_disagreement() -> None:
    engine = RoutedOcr(
        _Fixed("tesseract", "الرقم: م ع/357/46"),
        _Fixed("arabic", ""),
        enlarge_to=None,
        fine_tuned=_Fixed("arabic-ft", "الرقم: ح ع/٣٥٧/٤٦"),
    )
    result = engine.transcribe(load_bytes(PNG, "scan.png"))
    assert result.text == "الرقم: ح ع/٣٥٧/٤٦"
    assert len(result.warnings) == 1


def test_fine_tuned_recognizer_is_named_apart() -> None:
    assert OnnxArabicOcr().name == "onnxtr-arabic"
    assert OnnxArabicOcr(recognizer="models/parseq-arabic-ft2").name == "onnxtr-arabic-ft"


def test_recognizer_loads_from_a_local_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recognition = pytest.importorskip("onnxtr.models.recognition")
    calls: list[tuple[str, Any, str]] = []

    def parseq(path: str, input_shape: Any, vocab: str) -> str:
        calls.append((path, input_shape, vocab))
        return "parseq-model"

    monkeypatch.setattr(recognition, "parseq", parseq)
    config = {"arch": "parseq", "task": "recognition", "input_shape": [3, 32, 128], "vocab": "٠١ءآ"}
    (tmp_path / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    assert _load_recognizer(str(tmp_path)) == "parseq-model"
    assert calls == [(str(tmp_path / "model.onnx"), [3, 32, 128], "٠١ءآ")]


def test_a_folder_without_a_recognizer_config_is_a_clear_ocr_error(tmp_path: Path) -> None:
    pytest.importorskip("onnxtr")
    with pytest.raises(OcrError, match="not an OnnxTR recognizer folder"):
        _load_recognizer(str(tmp_path))
    (tmp_path / "config.json").write_text('{"arch": "no-such-arch"}', encoding="utf-8")
    with pytest.raises(OcrError, match="not an OnnxTR recognizer folder"):
        _load_recognizer(str(tmp_path))
