import pytest

from muaqqib.arabic._types import Span
from muaqqib.arabic.bidi import (
    LRI,
    LRM,
    PDI,
    RLM,
    Direction,
    base_direction,
    char_direction,
    find_ltr_segments,
    isolate_ltr_segments,
    strip_bidi_controls,
)


def texts(sentence: str) -> list[str]:
    return [segment.text for segment in find_ltr_segments(sentence)]


# --- Control characters -------------------------------------------------------


def test_strip_bidi_controls() -> None:
    dirty = f"{RLM}رقم الطلب{LRM} 117{RLM}\u202b نص\u202c"
    assert strip_bidi_controls(dirty) == "رقم الطلب 117 نص"


def test_strip_keeps_zero_width_joiners_used_in_arabic() -> None:
    assert strip_bidi_controls("لا\u200cبأس") == "لا\u200cبأس"


# --- Direction ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("char", "direction"),
    [
        ("ع", Direction.RTL),
        ("א", Direction.RTL),
        ("R", Direction.LTR),
        ("é", Direction.LTR),
        ("7", Direction.NEUTRAL),
        ("٧", Direction.NEUTRAL),
        ("-", Direction.NEUTRAL),
        (" ", Direction.NEUTRAL),
    ],
)
def test_char_direction(char: str, direction: Direction) -> None:
    assert char_direction(char) is direction


@pytest.mark.parametrize(
    ("text", "direction"),
    [
        ("بالإشارة إلى REF-117", Direction.RTL),
        ("REF-117 بالإشارة", Direction.LTR),
        ("2024/117 - رقم", Direction.RTL),  # digits are weak, first strong char decides
        ("١٤٤٧/٠٦/١٥", Direction.NEUTRAL),
        ("", Direction.NEUTRAL),
    ],
)
def test_base_direction(text: str, direction: Direction) -> None:
    assert base_direction(text) is direction


# --- Latin segments in Arabic sentences ---------------------------------------


def test_reference_number_in_official_sentence() -> None:
    text = "بالإشارة إلى خطابكم رقم REF-2024/117 وتاريخ ١٤٤٧/٠٣/٠٢هـ بشأن تجديد السجل التجاري."
    (segment,) = find_ltr_segments(text)
    assert segment.text == "REF-2024/117"
    assert segment.span.slice(text) == "REF-2024/117"
    assert text[segment.span.start - 4 : segment.span.start] == "رقم "


def test_offsets_are_logical_not_visual() -> None:
    text = "رقم ABC-1"
    (segment,) = find_ltr_segments(text)
    assert segment.span == Span(4, 9)


def test_email_and_company_name_and_trailing_punctuation() -> None:
    text = "يرجى التواصل مع شركة Saudi Aramco على البريد info@aramco.com.sa، وشكراً."
    assert texts(text) == ["Saudi Aramco", "info@aramco.com.sa"]


def test_multiple_spaces_split_segments() -> None:
    assert texts("Ref  117 Doc") == ["Ref", "117 Doc"]


def test_trailing_connector_is_excluded() -> None:
    assert texts("المرجع: MOI/HR/ ثم") == ["MOI/HR"]


def test_western_number_alone_is_a_segment_but_arabic_indic_is_not() -> None:
    assert texts("رقم الهوية 1234567897 ورقم الإقامة ٢٣٤٥٦٧٨٩٠٤") == ["1234567897"]


def test_iban_with_spaces_is_one_segment() -> None:
    assert texts("الآيبان: SA03 8000 0000 6080 1016 7519 فقط") == ["SA03 8000 0000 6080 1016 7519"]


def test_no_latin() -> None:
    assert find_ltr_segments("إدارة الأحوال المدنية") == []


def test_text_ending_in_latin() -> None:
    assert texts("رقم القيد CR") == ["CR"]


# --- Isolation ----------------------------------------------------------------


def test_isolate_wraps_each_segment() -> None:
    text = "رقم REF-2024/117 والبريد a@b.sa."
    isolated = isolate_ltr_segments(text)
    assert isolated == f"رقم {LRI}REF-2024/117{PDI} والبريد {LRI}a@b.sa{PDI}."


def test_isolate_is_reversible() -> None:
    text = "بالإشارة إلى خطابكم رقم REF-2024/117 وتاريخ 2025-12-06م"
    assert strip_bidi_controls(isolate_ltr_segments(text)) == text


def test_isolate_without_latin_is_identity() -> None:
    assert isolate_ltr_segments("السلام عليكم") == "السلام عليكم"
