from muaqqib.agent.decision import classify, decide
from muaqqib.guardrails.confidence import ConfidenceGate
from muaqqib.schemas.decision import ReplyKind, Requirement, ToolName
from tests.fakes import confidence, validated_letter


def _tools(decision: object) -> list[str]:
    return [str(a.tool) for a in decision.actions]  # type: ignore[attr-defined]


def test_missing_documents_request_plans_all_four_actions_without_escalation() -> None:
    decision = decide(validated_letter())
    assert decision.requirement is Requirement.SUBMIT_DOCUMENTS
    assert decision.needs_reply
    assert decision.has_deadline
    assert not decision.escalate
    assert _tools(decision) == [
        "file_document",
        "create_deadline",
        "build_checklist",
        "draft_reply",
    ]
    deadline = decision.planned(ToolName.CREATE_DEADLINE)[0]
    assert deadline.deadline_index == 0
    assert not deadline.needs_confirmation
    assert decision.planned(ToolName.DRAFT_REPLY)[0].reply_kind is ReplyKind.SUBMISSION
    assert decision.confidence == 0.9  # the weakest of document_type and deadlines
    assert decision.blocked == []


def test_prompt_injection_is_filed_and_escalated_and_nothing_else() -> None:
    decision = decide(validated_letter(injection_suspected=True))
    assert _tools(decision) == ["file_document", "escalate"]
    assert {b.tool for b in decision.blocked} == {
        ToolName.CREATE_DEADLINE,
        ToolName.BUILD_CHECKLIST,
        ToolName.DRAFT_REPLY,
    }
    assert decision.escalation_reasons[0] == "document contains instructions aimed at an AI system"
    assert any("treated as data only" in line for line in decision.rationale)


def test_low_deadline_confidence_schedules_for_confirmation_and_escalates() -> None:
    decision = decide(validated_letter(confidence=confidence(deadlines=0.55)))
    deadline = decision.planned(ToolName.CREATE_DEADLINE)[0]
    assert deadline.needs_confirmation
    assert decision.escalate
    assert "low confidence in deadlines (0.55)" in decision.escalation_reasons
    assert "confirm deadline 2025-12-21 (low deadline confidence)" in decision.escalation_reasons
    assert decision.confidence == 0.55
    assert _tools(decision)[-1] == "escalate"


def test_threshold_comes_from_the_gate() -> None:
    strict = decide(validated_letter(), ConfidenceGate(0.96))
    assert strict.planned(ToolName.CREATE_DEADLINE)[0].needs_confirmation
    assert strict.planned(ToolName.DRAFT_REPLY) == []
    assert strict.blocked[0].tool is ToolName.DRAFT_REPLY


def test_approximate_deadline_needs_confirmation() -> None:
    issue = {
        "text": "١٤٤٧/٠٦/٣٠هـ",
        "calendar": "hijri",
        "year": 1447,
        "month": 6,
        "day": 30,
        "role": "issue",
    }
    text = "التاريخ: ١٤٤٧/٠٦/٣٠هـ\nخلال خمسة عشر يوماً من تاريخه"
    decision = decide(validated_letter(source_text=text, dates=[issue]))
    assert decision.planned(ToolName.CREATE_DEADLINE)[0].needs_confirmation
    reasons = [r for r in decision.escalation_reasons if "approximate" in r]
    assert len(reasons) == 1, "an approximate deadline is reported once, not twice"


def test_undatable_deadline_is_blocked_and_escalated() -> None:
    decision = decide(validated_letter(dates=[]))
    assert decision.planned(ToolName.CREATE_DEADLINE) == []
    assert decision.blocked[0].tool is ToolName.CREATE_DEADLINE
    assert not decision.has_deadline
    assert any("could not be dated" in r for r in decision.escalation_reasons)


def test_low_document_type_confidence_withholds_the_reply() -> None:
    decision = decide(validated_letter(confidence=confidence(document_type=0.4)))
    assert decision.planned(ToolName.DRAFT_REPLY) == []
    assert decision.blocked[0].tool is ToolName.DRAFT_REPLY
    assert "reply withheld" in " ".join(decision.rationale)
    assert decision.escalate


def test_informational_notification_is_only_filed() -> None:
    doc = validated_letter(
        document_type="notification",
        required_documents=[],
        required_actions=[],
        deadlines=[],
        subject="تعديل مواعيد الدوام الرسمي خلال شهر رمضان",
    )
    decision = decide(doc)
    assert decision.requirement is Requirement.INFORMATIONAL
    assert not decision.needs_reply
    assert _tools(decision) == ["file_document"]
    assert "informational" in decision.rationale[-1]


def test_correspondence_referring_to_our_letter_gets_an_acknowledgement() -> None:
    doc = validated_letter(
        document_type="correspondence",
        required_documents=[],
        required_actions=[],
        deadlines=[],
    )
    decision = decide(doc)
    assert classify(doc) is Requirement.REPLY
    assert decision.planned(ToolName.DRAFT_REPLY)[0].reply_kind is ReplyKind.ACKNOWLEDGEMENT


def test_form_with_actions_takes_action_and_needs_no_reply() -> None:
    doc = validated_letter(
        document_type="form",
        required_documents=[],
        required_actions=["تعبئة النموذج وتوقيعه"],
    )
    decision = decide(doc)
    assert decision.requirement is Requirement.TAKE_ACTION
    assert not decision.needs_reply
    assert _tools(decision) == ["file_document", "create_deadline", "build_checklist"]


def test_decisions_are_deterministic() -> None:
    doc = validated_letter(confidence=confidence(issuing_body=0.3))
    assert decide(doc) == decide(doc)
