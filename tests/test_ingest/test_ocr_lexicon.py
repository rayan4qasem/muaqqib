import pytest

from muaqqib.ingest.ocr_lexicon import Lexicon, admin_lexicon, correct_text, skeleton


@pytest.mark.parametrize(
    ("ocr", "fixed"),
    [
        ("إدارة الرخص الإنشانية", "إدارة الرخص الإنشائية"),
        ("نأمل تزويدنا بالمستتدات المطلوية", "نأمل تزويدنا بالمستندات المطلوبة"),
        ("وتقيلوا خالص التحية والتقديز،،،", "وتقبلوا خالص التحية والتقدير،،،"),
        ("تفيدكم بأن المتشأة", "نفيدكم بأن المنشأة"),
        ("الأحوال المدثية", "الأحوال المدنية"),
    ],
)
def test_lost_dots_are_put_back(ocr: str, fixed: str) -> None:
    assert correct_text(ocr) == fixed


@pytest.mark.parametrize(
    "text",
    [
        "خالد بن سعد العطيري",  # a family name the list does not know
        "تهيئة الموقع",  # a real word one dot away from تهنئة
        "رقم السجل التجاري: ٢٠٥٠٢٥٠٢١٠ SA2720695892628157368353",
        "بنت",  # too short to judge
        "",
    ],
)
def test_words_that_are_right_or_unknown_are_kept(text: str) -> None:
    assert correct_text(text) == text


def test_an_ambiguous_reading_is_kept() -> None:
    words = Lexicon.from_words(["# two words with one skeleton", "الخبرة", "الحبرة", ""])
    assert words.words == frozenset({"الخبرة", "الحبرة"})
    assert words.correction("الجبرة") is None
    assert correct_text("الجبرة", words) == "الجبرة"


def test_prefixes_are_kept_around_the_corrected_word() -> None:
    assert correct_text("وبالمتشأة") == "وبالمنشأة"
    assert admin_lexicon().known("وللمنشأة")
    assert skeleton("نفيدكم") == skeleton("تفيدكم")


def test_the_bundled_list_has_only_single_words() -> None:
    words = admin_lexicon().words
    assert len(words) > 500
    assert all(w and " " not in w for w in words)
