import pytest
from pydantic import ValidationError

from muaqqib.tools import ToolError
from muaqqib.tools.escalate import EscalateArgs, Priority, escalate
from tests.fakes import LETTER, NATIONAL_ID, validated_letter


def test_escalation_masks_identity_numbers_and_lists_withheld_actions() -> None:
    result = escalate(
        EscalateArgs(
            document=validated_letter(),
            reasons=[f"identifier_format in identifiers: {NATIONAL_ID} bad_checksum"],
            withheld=["draft_reply: owner ID ١٠٩٣٨٤٧٢٦٥ unreadable"],
        )
    )
    assert result.priority is Priority.HIGH
    assert NATIONAL_ID not in result.summary
    assert "[national_id …65]" in result.reasons[0]
    assert result.withheld == ["draft_reply: owner ID [national_id …65] unreadable"]
    assert "Why a person is needed:" in result.summary
    assert "Not done by the agent:" in result.summary
    assert result.status == "open"


def test_normal_priority_and_injection_priority() -> None:
    normal = escalate(
        EscalateArgs(document=validated_letter(), reasons=["low confidence in issuing_body (0.50)"])
    )
    assert normal.priority is Priority.NORMAL
    assert "Not done by the agent" not in normal.summary
    injected = escalate(
        EscalateArgs(document=validated_letter(injection_suspected=True), reasons=["review"])
    )
    assert injected.priority is Priority.HIGH


def test_reasons_are_required() -> None:
    with pytest.raises(ValidationError):
        EscalateArgs(document=validated_letter(), reasons=[])
    with pytest.raises(ToolError, match="non-empty reason"):
        escalate(EscalateArgs(document=validated_letter(), reasons=["  "]))


def test_a_failed_identifier_checksum_is_high_priority() -> None:
    misread = "١٠٩٣٨٤٧٢٦٦"  # last digit misread
    doc = validated_letter(
        LETTER.replace("١٠٩٣٨٤٧٢٦٥", misread),
        identifiers=[{"kind": "national_id", "value": misread}],
    )
    result = escalate(EscalateArgs(document=doc, reasons=["identifier_checksum in identifiers"]))
    assert result.priority is Priority.HIGH


def test_a_truncated_letter_is_high_priority() -> None:
    cut = LETTER[: LETTER.index("نأمل تزويدنا") + len("نأمل تزويدنا بالمستندات")]
    doc = validated_letter(cut)
    assert doc.needs_review
    assert "truncated in source_text" in doc.review_reasons
    result = escalate(EscalateArgs(document=doc, reasons=doc.review_reasons))
    assert result.priority is Priority.HIGH
