from datetime import date

import pytest

from muaqqib.tools import ToolError
from muaqqib.tools.build_checklist import BuildChecklistArgs, ItemKind, build_checklist
from tests.fakes import validated_letter


def test_documents_become_items_and_the_generic_send_action_is_dropped() -> None:
    checklist = build_checklist(BuildChecklistArgs(document=validated_letter()))
    assert [item.text for item in checklist.items] == [
        "صورة سارية من هوية المالك",
        "شهادة التسجيل في ضريبة القيمة المضافة",
        "خطاب من البنك يثبت الحساب",
    ]
    assert all(item.kind is ItemKind.DOCUMENT for item in checklist.items)
    assert checklist.due == date(2025, 12, 21)
    assert checklist.due_is_exact


def test_diacritized_and_bare_duplicates_merge() -> None:
    doc = validated_letter(
        required_documents=["صُورَةُ الهُوِيَّةِ الوطنية", "صورة الهوية الوطنية", "  "],
        required_actions=["مراجعة مكتب العمل", "مراجعة مكتب العمل."],
    )
    checklist = build_checklist(BuildChecklistArgs(document=doc))
    assert [(i.text, i.kind) for i in checklist.items] == [
        ("صُورَةُ الهُوِيَّةِ الوطنية", ItemKind.DOCUMENT),
        ("مراجعة مكتب العمل", ItemKind.ACTION),
    ]


def test_actions_only_and_markdown() -> None:
    doc = validated_letter(
        required_documents=[], required_actions=["سداد رسوم التجديد", "تحديث بيانات المنشأة"]
    )
    markdown = build_checklist(BuildChecklistArgs(document=doc)).to_markdown()
    assert markdown.splitlines() == [
        "### المطلوب: استكمال متطلبات طلب تجديد الترخيص",
        "Due by 2025-12-21",
        "- [ ] سداد رسوم التجديد",
        "- [ ] تحديث بيانات المنشأة",
    ]
    with pytest.raises(ToolError):
        build_checklist(BuildChecklistArgs(document=doc, include_actions=False))


def test_undated_checklist_and_empty_document() -> None:
    doc = validated_letter(deadlines=[], required_actions=["حضور الاجتماع"], required_documents=[])
    checklist = build_checklist(BuildChecklistArgs(document=doc))
    assert checklist.due is None
    assert "Due by" not in checklist.to_markdown()
    empty = validated_letter(required_documents=[], required_actions=[])
    with pytest.raises(ToolError, match="no documents or actions"):
        build_checklist(BuildChecklistArgs(document=empty))
