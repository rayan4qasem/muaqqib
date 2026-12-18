from datetime import date

import pytest

from muaqqib.extraction.pipeline import extract_loaded
from muaqqib.extraction.rules import ABSENT_AS_EXPECTED, MISSING, RuleExtractor
from muaqqib.ingest.loader import load_bytes
from muaqqib.schemas.document import DateRole, DeadlineBasis, DocumentType
from tests.fakes import IQAMA, LETTER, NATIONAL_ID


def test_rules_extract_a_standard_letter() -> None:
    output = RuleExtractor().extract(LETTER)
    payload = output.payload
    assert output.calls == 0
    assert output.usage.total_tokens == 0
    assert payload.document_type is DocumentType.OFFICIAL_REQUEST
    assert payload.issuing_body == "الإدارة العامة للتراخيص التجارية"
    assert payload.reference_number == "ت/٤٧/١٢٥٨"
    assert payload.related_reference == "REF-2024/117"
    assert payload.subject == "استكمال متطلبات طلب تجديد الترخيص"
    assert payload.recipient == "مدير مؤسسة النخبة للخدمات اللوجستية"
    roles = [d.role for d in payload.dates]
    assert roles == [DateRole.ISSUE, DateRole.ISSUE, DateRole.REFERENCE]
    (deadline,) = payload.deadlines
    assert deadline.days == 15
    assert deadline.counts_from is DeadlineBasis.ISSUE_DATE
    kinds = sorted(str(i.kind) for i in payload.identifiers)
    assert kinds == ["commercial_registration", "iban", "national_id", "vat"]
    assert len(payload.required_documents) == 3


def test_rules_full_pipeline_dates_the_deadline() -> None:
    run = extract_loaded(load_bytes(LETTER.encode(), "letter.txt"), RuleExtractor())
    assert run.document.deadlines[0].act_by == date(2025, 12, 21)
    assert run.ocr is None
    assert run.input_tokens == run.output_tokens == 0


def test_mixed_numerals_weeks_and_receipt_basis() -> None:
    text = (
        "الرقم: 1447/ق/88\n"
        "التاريخ: 15/6/1447 هـ\n"
        "الموضوع: إخطار بمخالفة\n"
        f"نحيطكم علماً بتسجيل مخالفة على المقيم رقم الإقامة {IQAMA} وصاحب العمل "
        f"رقم الهوية ١٠٩٣٨٤٧٢٦٥، وعليكم سداد الغرامة خلال أسبوعين من تاريخ إبلاغكم بهذا الإخطار."
    )
    payload = RuleExtractor().extract(text).payload
    assert payload.document_type is DocumentType.NOTIFICATION
    assert payload.reference_number == "1447/ق/88"
    (issue,) = payload.dates
    assert (issue.year, issue.month, issue.day) == (1447, 6, 15)
    (deadline,) = payload.deadlines
    assert deadline.days == 14
    assert deadline.counts_from is DeadlineBasis.RECEIPT
    values = {i.value: i.kind for i in payload.identifiers}
    assert values[IQAMA] == "iqama"
    assert values["١٠٩٣٨٤٧٢٦٥"] == "national_id"
    assert NATIONAL_ID not in values  # verbatim, not normalized
    assert payload.required_actions


def test_explicit_due_date_and_forms() -> None:
    text = (
        "نموذج طلب إصدار شهادة\n"
        "الاسم: سارة أحمد العتيبي\n"
        "رقم الهوية الوطنية: ١٠٩٣٨٤٧٢٦٥\n"
        "يرجى إعادة النموذج في موعد أقصاه ١٤٤٧/٠٧/٠١هـ\n"
        "تاريخ الطلب: 2025-12-06\n"
    )
    payload = RuleExtractor().extract(text).payload
    assert payload.document_type is DocumentType.FORM
    assert payload.reference_number is None
    assert payload.confidence.reference_number == ABSENT_AS_EXPECTED  # forms carry none
    deadline_dates = [d for d in payload.dates if d.role is DateRole.DEADLINE]
    assert len(deadline_dates) == 1
    assert payload.deadlines[-1].due_date == deadline_dates[0]
    gregorian = [d for d in payload.dates if d.calendar == "gregorian"]
    assert (gregorian[0].year, gregorian[0].month, gregorian[0].day) == (2025, 12, 6)


def test_unknown_number_words_and_english_and_fallback_type() -> None:
    text = "Dear Sir,\nPlease find attached. خلال بضعة أيام سنرد عليكم."
    payload = RuleExtractor().extract(text).payload
    assert payload.deadlines[0].days is None
    assert payload.language == "mixed"
    assert payload.document_type is DocumentType.CORRESPONDENCE
    assert RuleExtractor().extract("Thank you for your letter.").payload.language == "en"


def test_cr_by_context_and_long_letterhead() -> None:
    text = "\n".join(["أ", "ب", "ج", "د", "هـ", "الرقم: 1"]) + "\nسجل تجاري ٤٠٣٠١٢٣٤٥٦"
    payload = RuleExtractor().extract(text).payload
    assert payload.issuing_body is None
    assert payload.identifiers[0].kind == "commercial_registration"


def test_a_limit_with_no_count_becomes_an_undated_deadline() -> None:
    text = (
        "الموضوع: طلب بيانات\n"
        "نأمل تزويدنا بكشف الرواتب للربع الأخير بأسرع وقت ممكن، وذلك لاستكمال الإجراءات."
    )
    (deadline,) = RuleExtractor().extract(text).payload.deadlines
    assert deadline.days is None
    assert deadline.due_date is None
    assert deadline.text == "بأسرع وقت ممكن"
    assert deadline.counts_from is DeadlineBasis.OTHER


def test_an_unreadable_count_becomes_an_undated_deadline() -> None:
    # OCR turned "(٣٠) يوماً" into Latin noise; the limit is still there.
    text = "عليكم تقديم الاعتراض خلال (٣٠) yoma من تاريخ إبلاغكم بهذا القرار."
    (deadline,) = RuleExtractor().extract(text).payload.deadlines
    assert deadline.days is None
    assert deadline.counts_from is DeadlineBasis.RECEIPT


def test_a_counted_limit_is_not_reported_twice() -> None:
    text = "نأمل الرد خلال عشرة أيام من تاريخه دون تأخير."
    deadlines = RuleExtractor().extract(text).payload.deadlines
    assert [d.days for d in deadlines] == [10]  # urgency, not a second deadline
    text = "نأمل الرد خلال (١٠) أيام من تاريخه."
    assert [d.days for d in RuleExtractor().extract(text).payload.deadlines] == [10]


def test_undated_limits_send_the_letter_to_a_person() -> None:
    text = LETTER.replace("خلال خمسة عشر يوماً من تاريخه", "على وجه السرعة")
    run = extract_loaded(load_bytes(text.encode(), "letter.txt"), RuleExtractor())
    assert run.document.needs_review
    assert any("could not be dated" in r for r in run.document.review_reasons)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("الرقم: م ع/2554/46", "م ع/2554/46"),
        ("الرقم : ص ن / ٤٧ / ٣٣٠١", "ص ن / ٤٧ / ٣٣٠١"),
        ("رقم الصادر: 1447/ق/88   ", "1447/ق/88"),
        ("الرقم: أ ب ج/١٢٠    التاريخ: ١٤٤٧/٠٢/١٠هـ", "أ ب ج/١٢٠"),
        ("الرقم: HR-2025-0042 التاريخ: 2025/01/05م", "HR-2025-0042"),
        ("الرقم: 77/ت    المرفقات: ٣", "77/ت"),
    ],
)
def test_references_keep_inner_spaces_and_stop_at_the_next_field(line: str, expected: str) -> None:
    text = f"المملكة العربية السعودية\n{line}\nالموضوع: طلب إفادة\n"
    assert RuleExtractor().extract(text).payload.reference_number == expected


_OPEN = "المكرم/ مدير الشركة    المحترم\nالسلام عليكم ورحمة الله وبركاته، وبعد:\n"
_CLOSE = "\nوتقبلوا تحياتنا،،،\nمدير الإدارة"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # Courtesy and information letters: a letter that asks for nothing.
        ("نهنئكم بمناسبة افتتاح فرعكم الجديد في مدينة أبها، متمنين لكم التوفيق.", "correspondence"),
        (
            "نفيدكم بأن موعد الزيارة الميدانية قد تأجل، وسيتم إشعاركم بالموعد الجديد.",
            "correspondence",
        ),
        ("نود إبلاغكم بأن المهندس خالد هو ممثلنا في اللجنة الفنية المشتركة.", "correspondence"),
        # "We inform you" followed by a decision or sanction is a notification.
        ("نفيدكم بأنه تقرر إيقاف الخدمات عن المنشأة لحين تصحيح الوضع.", "notification"),
        ("نفيدكم برفض طلبكم لعدم استيفاء الشروط النظامية.", "notification"),
        ("نوجه إليكم هذا الإخطار بانتهاء مدة العقد المبرم بيننا.", "notification"),
        # Requests keep their cues.
        ("نرجو منكم تزويدنا بنسخة من عقد الإيجار ساري المفعول.", "official_request"),
        ("يرجى مراجعة مكتب الخدمات لاستلام الشهادة.", "official_request"),
    ],
)
def test_document_type_from_letter_evidence(body: str, expected: str) -> None:
    payload = RuleExtractor().extract(_OPEN + body + _CLOSE).payload
    assert payload.document_type == expected
    assert payload.confidence.document_type == 0.75  # decided on evidence


def test_text_that_is_not_a_letter_falls_back_with_low_confidence() -> None:
    payload = RuleExtractor().extract("ملاحظات الاجتماع: مراجعة الميزانية والخطة").payload
    assert payload.document_type is DocumentType.CORRESPONDENCE
    assert payload.confidence.document_type == MISSING


def test_a_letter_without_a_reference_is_still_low_confidence() -> None:
    payload = RuleExtractor().extract(_OPEN + "نرجو تزويدنا بالبيان." + _CLOSE).payload
    assert payload.reference_number is None
    assert payload.confidence.reference_number == MISSING


def test_a_ten_digit_reference_number_is_not_an_identifier() -> None:
    text = (
        "الرقم: ٤٤٧٨٦٢٧٧١٠\nالتاريخ: ١٤٤٧/١١/١٧هـ\n"
        "إشارة إلى خطابكم رقم 4471234567 بشأن المندوب\n"
        "نفيدكم بأن السيد/ عبدالله علي الدوسري هوية وطنية رقم ١١٤٦٢٣٦٢٠١ هو مندوب المؤسسة."
    )
    payload = RuleExtractor().extract(text).payload
    assert payload.reference_number == "٤٤٧٨٦٢٧٧١٠"
    assert [(str(i.kind), i.value) for i in payload.identifiers] == [("national_id", "١١٤٦٢٣٦٢٠١")]


def test_sentence_punctuation_after_a_reference_is_not_part_of_it() -> None:
    text = "الرقم: ت/46/8014.\nإشارة إلى خطابكم رقم ١٦٧٢/١٤٤٧، بشأن الطلب\nالتاريخ: ١٤٤٧/٠٢/١٣هـ"
    payload = RuleExtractor().extract(text).payload
    assert payload.reference_number == "ت/46/8014"
    assert payload.related_reference == "١٦٧٢/١٤٤٧"
