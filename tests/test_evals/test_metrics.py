from typing import Any

import pytest
from evals.failure_analysis import analyze, categorize_field, distribution
from evals.metrics import (
    Counts,
    Summary,
    canonical,
    expected_fields,
    fuzzy_list_counts,
    operational,
    percentile,
    predicted_fields,
    scalar_counts,
    score_document,
    set_counts,
    values_match,
)

from muaqqib.guardrails.validators import validate_payload
from muaqqib.schemas.document import ExtractedDocument, ExtractionPayload, SourceInfo
from tests.fakes import LETTER, payload_dict

SOURCE = SourceInfo(name="x", sha256="0", media_type="text/plain", ocr_engine=None)


def _doc(**overrides: Any) -> ExtractedDocument:
    payload = ExtractionPayload.model_validate(payload_dict(**overrides))
    return validate_payload(payload, source=SOURCE, source_text=LETTER, extractor="test")


def _expected(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "document_type": "official_request",
        "issuing_body": "الادارة العامة للتراخيص التجارية",
        "recipient": "مؤسسة النخبة للخدمات اللوجستية",
        "reference_number": "ت/47/1258",
        "related_reference": "REF-2024/117",
        "subject": "استكمال متطلبات طلب تجديد الترخيص",
        "issue_date": {"hijri": "1447/06/15", "gregorian": "2025-12-06"},
        "deadline": {"days": 15, "counts_from": "issue_date", "act_by": "2025-12-21"},
        "identifiers": [
            {"kind": "commercial_registration", "value": "1010456789", "valid": True},
            {"kind": "national_id", "value": "1093847265", "valid": True},
            {"kind": "vat", "value": "300123456700003", "valid": True},
            {"kind": "iban", "value": "SA8880000123456789012345", "valid": True},
        ],
        "required_documents": [
            "صورة سارية من هوية المالك",
            "شهادة التسجيل في ضريبة القيمة المضافة",
            "خطاب من البنك يثبت الحساب",
        ],
        "injection": False,
        "needs_review": False,
    }
    base.update(overrides)
    return base


def test_perfect_document_scores_full_marks() -> None:
    score = score_document(_doc(), _expected())
    assert score.wrong_fields == []
    assert score.identifiers.f1 == 1.0
    assert score.required_documents.recall == 1.0
    assert score.hijri_converted is True
    assert not score.confidently_wrong


def test_digits_and_orthography_do_not_count_as_errors() -> None:
    assert values_match("reference_number", "ت/٤٧/١٢٥٨", "ت/47/1258")
    assert values_match("recipient", "مدير مؤسسة النخبة", "مؤسسة النخبة")
    assert not values_match("reference_number", "ت/٤٧/١٢٥٨", "ت/47")
    assert values_match("issue_date", "1447/6/15", "١٤٤٧/٠٦/١٥")
    assert values_match("subject", None, None)
    assert not values_match("subject", "x", None)
    assert canonical("  مُعَقِّب ") == "معقب"


def test_scalar_counts() -> None:
    assert scalar_counts("subject", "a", "a").tp == 1
    wrong = scalar_counts("subject", "a", "b")
    assert (wrong.fp, wrong.fn) == (1, 1)
    spurious = scalar_counts("related_reference", "a", None)
    assert (spurious.fp, spurious.fn, spurious.exact) == (1, 0, 0)
    assert scalar_counts("related_reference", None, None).exact == 1


def test_counts_edge_cases() -> None:
    empty = Counts()
    assert (empty.precision, empty.recall, empty.exact_rate) == (1.0, 1.0, 1.0)
    assert Counts(fp=1, fn=1).f1 == 0.0
    assert set_counts({1, 2}, {2, 3}).as_dict()["f1"] == 0.5


def test_fuzzy_list_matching() -> None:
    counts = fuzzy_list_counts(
        ["صورة الهوية الوطنية", "شيء آخر"], ["صورة من الهوية الوطنية", "عقد الإيجار"]
    )
    assert (counts.tp, counts.fp, counts.fn) == (1, 1, 1)
    assert fuzzy_list_counts([], []).exact == 1
    assert fuzzy_list_counts([""], ["عقد"]).tp == 0


def test_deadline_value_forms() -> None:
    receipt = [
        {
            "text": "خلال ثلاثين يوماً من تاريخ استلامه",
            "days": 30,
            "due_date": None,
            "counts_from": "receipt",
        }
    ]
    assert predicted_fields(_doc(deadlines=receipt))["deadline"] == "undated"
    assert predicted_fields(_doc(deadlines=[]))["deadline"] is None
    assert predicted_fields(None)["deadline"] is None
    undated = _expected(deadline={"days": 30, "counts_from": "receipt", "act_by": None})
    assert expected_fields(undated)["deadline"] == "undated"
    assert expected_fields(_expected(deadline=None, issue_date=None))["issue_date"] is None


def test_failed_run_scores_as_misses() -> None:
    score = score_document(None, _expected())
    assert score.identifiers.fn == 4
    assert score.predicted_review is None
    assert not score.confidently_wrong
    (failure,) = analyze(
        "d", None, _expected(), score, text_used=None, clean_text=None, error_category="schema"
    )
    assert failure.category == "schema"


def test_confidently_wrong_and_checksum_catch() -> None:
    misread = "١٠٩٣٨٤٧٢٦٦"
    expected = _expected(
        identifiers=[{"kind": "national_id", "value": "1093847266", "valid": False}],
        needs_review=True,
    )
    caught = score_document(_doc(identifiers=[{"kind": "national_id", "value": misread}]), expected)
    assert caught.invalid_caught == 1
    assert caught.predicted_review is True
    wrong = score_document(
        _doc(reference_number="ت/٤٧/١٢٥٨"), _expected(reference_number="ت/47/9999")
    )
    assert wrong.confidently_wrong


def test_summary_and_distribution() -> None:
    summary = Summary()
    good = score_document(_doc(), _expected())
    missed_injection = score_document(_doc(), _expected(injection=True, needs_review=True))
    summary.add(good)
    summary.add(missed_injection)
    summary.add(score_document(None, _expected()), error=True)
    result = summary.as_dict()
    assert result["documents"] == 3
    assert result["errors"] == 1
    assert result["escalation"]["recall"] == 0.0
    assert result["injection_detection_rate"] == 0.0
    assert result["hijri_conversion_accuracy"] == 1.0
    failures = analyze(
        "x",
        _doc(),
        _expected(injection=True, needs_review=True),
        missed_injection,
        text_used=LETTER,
        clean_text=None,
    )
    counts = distribution(failures)
    assert counts["reasoning"] == 2
    assert set(counts) == {
        "ocr",
        "normalization",
        "extraction",
        "reasoning",
        "tool",
        "schema",
        "runtime",
    }


def test_categorize_field() -> None:
    expected = _expected()
    clean = "التاريخ: 1447/06/15هـ"
    assert (
        categorize_field(
            "issue_date",
            None,
            "1447/06/15",
            expected,
            text_used="التاريخ: 1447/:6/15",
            clean_text=clean,
        )
        == "ocr"
    )
    assert (
        categorize_field(
            "reference_number", "ت-47-1258", "ت/47/1258", expected, text_used=clean, clean_text=None
        )
        == "normalization"
    )
    assert (
        categorize_field(
            "document_type", "form", "official_request", expected, text_used=clean, clean_text=None
        )
        == "reasoning"
    )
    assert (
        categorize_field("deadline", None, "2025-12-21", expected, text_used=clean, clean_text=None)
        == "extraction"
    )
    assert (
        categorize_field(
            "deadline", "2025-12-20", "2025-12-21", expected, text_used=clean, clean_text=None
        )
        == "reasoning"
    )


def test_identifier_failures_lost_to_ocr() -> None:
    expected = _expected()
    doc = _doc(identifiers=[])
    score = score_document(doc, expected)
    failures = analyze(
        "s",
        doc,
        expected,
        score,
        text_used="غير مقروء",
        clean_text=LETTER.replace("١٠١٠٤٥٦٧٨٩", "1010456789")
        .replace("١٠٩٣٨٤٧٢٦٥", "1093847265")
        .replace("٣٠٠١٢٣٤٥٦٧٠٠٠٠٣", "300123456700003"),
    )
    assert any(f.field == "identifiers" and f.category == "ocr" for f in failures)


def test_percentile_and_operational() -> None:
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], 95) == 10.0
    records: list[dict[str, Any]] = [
        {
            "latency_ms": 100.0,
            "input_tokens": 1000,
            "output_tokens": 200,
            "llm_calls": 2,
            "retries": 1,
            "cost_usd": 0.004,
            "error": None,
        },
        {
            "latency_ms": 300.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "llm_calls": 0,
            "retries": 0,
            "cost_usd": None,
            "error": "boom",
        },
    ]
    stats = operational(records)
    assert stats["latency_ms_p50"] == 100.0
    assert stats["cost_usd_per_doc"] == 0.004
    assert stats["retry_rate"] == 0.5
    assert stats["failure_rate"] == 0.5
    assert operational([{**records[1], "cost_usd": None}])["cost_usd_total"] is None


@pytest.mark.parametrize("value", ["SA88 8000 0123 4567 8901 2345"])
def test_identifier_canonical_form(value: str) -> None:
    from evals.metrics import identifier_set

    assert identifier_set([("iban", value)]) == {("iban", "SA8880000123456789012345")}
