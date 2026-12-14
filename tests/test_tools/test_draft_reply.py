import pytest

from muaqqib.schemas.decision import ReplyKind
from muaqqib.tools import ToolError
from muaqqib.tools.draft_reply import DraftReplyArgs, draft_reply
from muaqqib.tools.templates import load_template
from tests.fakes import validated_letter


def test_submission_letter_lists_documents_and_the_hijri_deadline() -> None:
    draft = draft_reply(
        DraftReplyArgs(
            document=validated_letter(),
            kind=ReplyKind.SUBMISSION,
            signatory="خالد بن فهد العتيبي، مدير المؤسسة",
        )
    )
    assert draft.status == "draft"
    assert draft.subject == "الرد على خطابكم رقم ت/٤٧/١٢٥٨"
    body = draft.body
    assert body.startswith("الموضوع: الرد على خطابكم رقم ت/٤٧/١٢٥٨\n")
    assert "السادة/ الإدارة العامة للتراخيص التجارية    المحترمين" in body
    assert (
        "إشارة إلى خطابكم رقم ت/٤٧/١٢٥٨ وتاريخ ١٤٤٧/٠٦/١٥هـ بشأن استكمال متطلبات طلب تجديد الترخيص،"
        in body
    )
    assert "١- صورة سارية من هوية المالك\n٢- شهادة التسجيل" in body
    assert "ضمن المهلة المحددة التي تنتهي في ١٤٤٧/٠٧/٠١هـ" in body
    assert "خالد بن فهد العتيبي، مدير المؤسسة" in body
    assert draft.placeholders == ["[التوقيع]"]
    assert draft.template.startswith("reply_submission.v1@")
    assert draft.in_reply_to == "ت/٤٧/١٢٥٨"


def test_acknowledgement_without_deadline_or_known_sender_leaves_placeholders() -> None:
    doc = validated_letter(
        issuing_body=None,
        recipient=None,
        reference_number=None,
        deadlines=[],
        document_type="notification",
    )
    draft = draft_reply(DraftReplyArgs(document=doc))
    assert draft.kind is ReplyKind.ACKNOWLEDGEMENT
    assert draft.subject == "بشأن استكمال متطلبات طلب تجديد الترخيص"
    assert "المهلة" not in draft.body
    assert "وجارٍ العمل على اتخاذ اللازم." in draft.body
    assert draft.placeholders == ["[الاسم والصفة]", "[التوقيع]", "[الجهة المرسلة]"]


def test_acknowledgement_promises_the_deadline_and_handles_a_bare_letter() -> None:
    draft = draft_reply(DraftReplyArgs(document=validated_letter()))
    assert "وسيتم تزويدكم بالمطلوب قبل انتهاء المهلة المحددة في ١٤٤٧/٠٧/٠١هـ." in draft.body
    bare = validated_letter(reference_number=None, subject=None, dates=[], deadlines=[])
    bare_draft = draft_reply(DraftReplyArgs(document=bare))
    assert bare_draft.subject == "[موضوع الخطاب]"
    assert "إشارة إلى خطابكم، نفيدكم" in bare_draft.body


def test_gregorian_issue_date_is_shown_in_hijri() -> None:
    gregorian = {
        "text": "٢٠٢٥/١٢/٠٦م",
        "calendar": "gregorian",
        "year": 2025,
        "month": 12,
        "day": 6,
        "role": "issue",
    }
    draft = draft_reply(DraftReplyArgs(document=validated_letter(dates=[gregorian])))
    assert "وتاريخ ١٤٤٧/٠٦/١٥هـ" in draft.body


def test_submission_needs_a_document_list() -> None:
    doc = validated_letter(required_documents=[])
    with pytest.raises(ToolError, match="list of requested documents"):
        draft_reply(DraftReplyArgs(document=doc, kind=ReplyKind.SUBMISSION))


def test_missing_template_version() -> None:
    with pytest.raises(FileNotFoundError):
        load_template("reply_submission", "v99")
