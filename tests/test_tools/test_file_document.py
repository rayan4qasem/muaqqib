from muaqqib.tools.file_document import FileDocumentArgs, file_document, topic_of
from tests.fakes import validated_letter


def test_files_a_missing_documents_request_by_hijri_year_and_sender() -> None:
    record = file_document(FileDocumentArgs(document=validated_letter()))
    assert record.category == "official_request/missing_documents"
    assert record.folder == (
        "1447/الإدارة العامة للتراخيص التجارية/official_request/missing_documents"
    )
    # Arabic-Indic digits become Western and "/" cannot split the file name into folders.
    assert record.file_name == "1447-06-15_ت-47-1258"
    assert record.tags == ["official_request", "missing_documents", "has_deadline"]
    assert record.reference_number == "ت/٤٧/١٢٥٨"


def test_topics_match_with_and_without_diacritics() -> None:
    renewal = validated_letter(subject="تَجْدِيد رخصة البلدية", required_actions=[])
    assert topic_of(renewal) == "renewal"
    fine = validated_letter(subject="إشعار بمخالفة", required_actions=["سداد الغرامة"])
    assert topic_of(fine) == "violation"
    plain = validated_letter(subject="شكر وتقدير", required_actions=[])
    assert topic_of(plain) == "general"


def test_undated_unreferenced_document_still_gets_a_stable_place() -> None:
    doc = validated_letter(
        dates=[],
        deadlines=[],
        reference_number=None,
        issuing_body=None,
        document_type="correspondence",
        subject="شكر وتقدير",
        required_actions=[],
        injection_suspected=True,
    )
    record = file_document(FileDocumentArgs(document=doc))
    assert record.folder == "undated/unknown_sender/correspondence/general"
    assert record.file_name == "undated_abababab"
    assert "injection_suspected" in record.tags
    assert "needs_review" in record.tags


def test_gregorian_only_issue_date_is_filed_under_its_year() -> None:
    gregorian = {
        "text": "٢٠٢٥/١٢/٠٦م",
        "calendar": "gregorian",
        "year": 2025,
        "month": 12,
        "day": 6,
        "role": "issue",
    }
    record = file_document(FileDocumentArgs(document=validated_letter(dates=[gregorian])))
    assert record.folder.startswith("1447/")  # converted, so letters sort by Hijri year
