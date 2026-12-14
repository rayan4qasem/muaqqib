import unicodedata

import pytest

from muaqqib.arabic._types import Span
from muaqqib.arabic.normalize import (
    DISPLAY_SAFE,
    DigitMode,
    NormalizationOptions,
    NormalizedText,
    equivalent,
    find_all,
    is_diacritic,
    normalize,
    normalize_for_matching,
    strip_diacritics,
    strip_tatweel,
    to_arabic_indic_digits,
    to_western_digits,
)

# --- Diacritics ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("diacritized", "bare"),
    [
        ("مُعَقِّب", "معقب"),
        ("وَزَارَةُ الدَّاخِلِيَّةِ", "وزاره الداخليه"),
        ("شُكْرًا جَزِيلًا", "شكرا جزيلا"),
        ("الرَّحْمٰن", "الرحمن"),  # superscript (dagger) alef
    ],
)
def test_diacritized_and_bare_forms_match(diacritized: str, bare: str) -> None:
    assert normalize_for_matching(diacritized) == normalize_for_matching(bare)
    assert equivalent(diacritized, bare)


def test_strip_diacritics_keeps_letters_and_display_variants() -> None:
    assert strip_diacritics("إِدَارَةُ الأَحْوَالِ المَدَنِيَّةِ") == "إدارة الأحوال المدنية"


def test_diacritics_are_kept_in_original() -> None:
    result = normalize("مُعَقِّب")
    assert result.original == "مُعَقِّب"
    assert result.normalized == "معقب"


@pytest.mark.parametrize("char", ["\u064e", "\u0651", "\u0652", "\u064b", "\u0670", "\u0610"])
def test_is_diacritic_true(char: str) -> None:
    assert is_diacritic(char)


@pytest.mark.parametrize("char", ["ب", "ا", "ء", "ۥ", "a", "١"])
def test_is_diacritic_false(char: str) -> None:
    assert not is_diacritic(char)


# --- Letter variants ----------------------------------------------------------


@pytest.mark.parametrize("variant", ["أحمد", "إحمد", "آحمد", "ٱحمد", "احمد"])
def test_alef_forms_unify(variant: str) -> None:
    assert normalize_for_matching(variant) == "احمد"


def test_teh_marbuta_and_alef_maksura_unify_for_matching() -> None:
    assert equivalent("مدرسة", "مدرسه")
    assert equivalent("على", "علي")
    assert equivalent("مستشفى الملك فهد", "مستشفي الملك فهد")


def test_lossy_merges_can_be_disabled() -> None:
    strict = NormalizationOptions(unify_teh_marbuta=False, unify_alef_maksura=False)
    assert not equivalent("مدرسة", "مدرسه", strict)
    assert not equivalent("على", "علي", strict)


def test_persian_letter_forms_from_ocr_unify() -> None:
    # Persian keheh and farsi yeh are common OCR substitutions for ك and ي.
    assert equivalent("شرکة", "شركة")
    assert equivalent("الریاض", "الرياض")


def test_tatweel_removed() -> None:
    assert normalize_for_matching("الســـــلام عليكم") == "السلام عليكم"
    assert strip_tatweel("جـدة") == "جدة"


def test_decomposed_alef_madda_matches_composed() -> None:
    decomposed = unicodedata.normalize("NFD", "آمنة")
    assert decomposed != "آمنة"
    assert normalize_for_matching(decomposed) == normalize_for_matching("آمنة") == "امنه"


def test_presentation_form_ligatures_fold() -> None:
    # PDF text extraction often yields isolated presentation forms such as ﻻ (U+FEFB).
    assert normalize_for_matching("\ufefb يوجد") == "لا يوجد"
    assert equivalent("\ufdf2", "الله")


def test_presentation_forms_can_be_kept() -> None:
    opts = NormalizationOptions(fold_presentation_forms=False)
    assert normalize("\ufefb", opts).normalized == "\ufefb"


# --- Digits -------------------------------------------------------------------


def test_mixed_numeral_systems_in_one_string() -> None:
    text = "خطاب رقم ٤٥/123 وتاريخ ١٤٤٧/06/١٥هـ"
    assert to_western_digits(text) == "خطاب رقم 45/123 وتاريخ 1447/06/15هـ"
    # Matching also drops the tatweel in the هـ (Hijri) suffix.
    assert normalize_for_matching(text) == "خطاب رقم 45/123 وتاريخ 1447/06/15ه"


def test_persian_digits_and_arabic_separators() -> None:
    assert to_western_digits("۱۲۳") == "123"
    assert to_western_digits("١٢٬٥٠٠٫٧٥ ريال") == "12,500.75 ريال"


def test_to_arabic_indic_digits() -> None:
    assert to_arabic_indic_digits("الرقم 1447/6/15 و ۷") == "الرقم ١٤٤٧/٦/١٥ و ٧"


def test_digit_round_trip() -> None:
    western = "0123456789"
    assert to_western_digits(to_arabic_indic_digits(western)) == western


def test_digit_modes() -> None:
    text = "١٢ 34 ۵"
    assert normalize(text, NormalizationOptions(digits=DigitMode.WESTERN)).normalized == "12 34 5"
    assert normalize(text, NormalizationOptions(digits=DigitMode.ARABIC_INDIC)).normalized == (
        "١٢ ٣٤ ٥"
    )
    assert normalize(text, NormalizationOptions(digits=DigitMode.KEEP)).normalized == text


# --- Presets ------------------------------------------------------------------


def test_display_safe_preserves_meaningful_distinctions() -> None:
    result = normalize("إلى مدرســة الأمل رقم ٣", DISPLAY_SAFE)
    assert result.normalized == "إلى مدرسة الأمل رقم 3"


# --- Offset map ---------------------------------------------------------------


def test_offset_map_has_one_entry_per_output_char() -> None:
    result = normalize("وَزَارَةُ الصِّحَّةِ")
    assert len(result.source_index) == len(result.normalized)
    for out_char, src in zip(result.normalized, result.source_index, strict=True):
        assert normalize_for_matching(result.original[src]) == out_char


def test_find_all_returns_original_spans_including_trailing_diacritics() -> None:
    text = "قام المُعَقِّبُ بمراجعة الجوازات، ثم عاد المعقب."
    spans = find_all(text, "معقب")
    assert [s.slice(text) for s in spans] == ["مُعَقِّبُ", "معقب"]


def test_find_all_across_alef_and_digit_variants() -> None:
    text = "إشارة إلى خطابكم رقم ٤٥٦ وتاريخ ١٤٤٧/٠٣/٠٢هـ بشأن الإقامة"
    assert [s.slice(text) for s in find_all(text, "رقم 456")] == ["رقم ٤٥٦"]
    assert [s.slice(text) for s in find_all(text, "الاقامه")] == ["الإقامة"]


def test_find_all_empty_needle_and_no_match() -> None:
    assert find_all("نص عربي", "") == []
    assert find_all("نص عربي", "ـَ") == []  # normalizes to nothing
    assert find_all("نص عربي", "إنجليزي") == []


def test_span_mapping_through_ligature() -> None:
    result = normalize("\ufefb بأس")  # U+FEFB is one original char, two normalized chars
    assert result.normalized == "لا باس"
    assert result.to_original_span(Span(0, 1)) == Span(0, 1)  # just "ل"
    assert result.to_original_span(Span(0, 2)) == Span(0, 1)
    assert result.original_text(Span(3, 6)) == "بأس"


def test_empty_spans_map_to_positions() -> None:
    result = normalize("مُعَقِّب")
    assert result.to_original_span(Span(0, 0)) == Span(0, 0)
    assert result.to_original_span(Span(4, 4)) == Span(len(result.original), len(result.original))


def test_span_outside_text_rejected() -> None:
    with pytest.raises(ValueError, match="outside"):
        normalize("نص").to_original_span(Span(0, 5))


def test_inconsistent_offset_map_rejected() -> None:
    with pytest.raises(ValueError, match="one entry"):
        NormalizedText(original="ab", normalized="ab", source_index=(0,))


def test_invalid_span_rejected() -> None:
    with pytest.raises(ValueError, match="invalid span"):
        Span(3, 1)


def test_empty_and_latin_text_pass_through() -> None:
    assert normalize("").normalized == ""
    assert normalize("REF-2024/117 info@moi.gov.sa").normalized == "REF-2024/117 info@moi.gov.sa"


def test_every_option_off_only_composes() -> None:
    off = NormalizationOptions(
        fold_presentation_forms=False,
        strip_bidi_controls=False,
        strip_diacritics=False,
        strip_tatweel=False,
        unify_alef=False,
        unify_teh_marbuta=False,
        unify_alef_maksura=False,
        unify_persian_letters=False,
        digits=DigitMode.KEEP,
    )
    text = "إلى شرکة الســلام رقم\u200f ١٢"
    assert normalize(text, off).normalized == text


def test_bidi_marks_from_copy_paste_do_not_break_matching() -> None:
    text = "رقم\u200f ٤٥٦\u200e"
    assert normalize_for_matching(text) == "رقم 456"
    # Removed characters after a match (here a trailing LRM) belong to its span.
    assert [s.slice(text) for s in find_all(text, "رقم 456")] == [text]
