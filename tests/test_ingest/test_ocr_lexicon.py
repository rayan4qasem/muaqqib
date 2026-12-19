import pytest

from muaqqib.ingest.ocr_lexicon import (
    Lexicon,
    admin_lexicon,
    correct_text,
    restore_listed_words,
    skeleton,
)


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


@pytest.mark.parametrize(
    ("text", "reading", "fixed"),
    [
        # a unit garbled by the fine-tuned reading: the deadline rule never saw يوماً
        (
            "خلال خمسة عشر ريوماً من تاريخه:",
            "خلال خمسة عشر يوماً من تاريخه:",
            "خلال خمسة عشر يوماً من تاريخه:",
        ),
        # a label split in two, beside a date only the main reading got right
        ("الموا وافق: ٢٠٢٥/١٠/٠٨م", "الموافق: 18/(١/:8 0م", "الموافق: ٢٠٢٥/١٠/٠٨م"),
    ],
)
def test_listed_words_are_taken_from_the_other_reading(text: str, reading: str, fixed: str) -> None:
    assert restore_listed_words(text, reading) == fixed


@pytest.mark.parametrize(
    ("text", "reading"),
    [
        # a name the list does not know stays as the main reading has it
        ("المكرم/ مدير مؤسسة المدار للصيانة", "المكرم/ مدير مؤسسة المدار للصيائة"),
        # numbers and references are never taken from the other reading
        ("الرقم: ١٤٤٧/ق/٧٦٢٢", "الرقم: ‎VAN SAE"),
        # the other reading's word is listed but too unlike the main one
        ("نأمل تزويدنا بالمستندات", "نأمل تزويدنا الموافق"),
        # both readings listed: the main one wins
        ("خلال أسبوع من تاريخه", "خلال شهر من تاريخه"),
    ],
)
def test_main_reading_is_kept_unless_a_listed_word_fixes_it(text: str, reading: str) -> None:
    assert restore_listed_words(text, reading) == text


def test_lines_the_other_reading_lacks_are_kept_and_its_extra_lines_are_not_added() -> None:
    text = "المملكة العربية السعودية\nخلال سبعة ريوماً"
    reading = "المملكة العربية السعودية\nسطر لم تقرأه القراءة الأولى\nخلال سبعة يوماً"
    assert restore_listed_words(text, reading) == "المملكة العربية السعودية\nخلال سبعة يوماً"
    assert restore_listed_words(text, "") == text
