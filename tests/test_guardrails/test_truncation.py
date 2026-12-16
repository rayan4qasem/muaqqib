"""Truncated-letter detection (README sections 7.1 and 8).

The eval set holds two truncated letters, both cut right after نأمل تزويدنا. These
cases use other openings, other sign-offs and other cut points, and include
complete letters that skip the sign-off formula, which must not be flagged.
"""

import pytest

from muaqqib.guardrails.truncation import scan_for_truncation
from tests.fakes import LETTER

CUT_OFF = [
    # Cut mid-sentence in the body, after various openings.
    "سعادة/ مدير عام الشركة    حفظه الله\nتحية طيبة وبعد،\n"
    "فبناءً على الاجتماع المنعقد بتاريخ ١٤٤٧/٠٣/٠٢هـ نود إحاطتكم بأنه تقرر تمديد",
    "المكرمة/ مديرة المدرسة    المحترمة\nالسلام عليكم ورحمة الله وبركاته وبعد\n"
    "نرفق لكم بيان المخالفات المرصودة على المبنى، ونأمل منكم المبادرة بإزالتها قبل",
    "السادة/ مؤسسة المدار    المحترمين\nالسلام عليكم ورحمة الله وبركاته، وبعـــد:\n\n"
    "إلحاقاً لخطابنا السابق، نفيدكم بأن اللجنة أوصت بما يلي:\n"
    "١- إيقاف صرف الدفعة الثالثة إلى حين تقديم المستخلص المعتمد من الاستشاري",
    # Diacritized, and cut before the body begins.
    "معالي الوكيل    سلّمه الله\nالسَّلامُ عليكم ورحمةُ الله وبركاتُه، وبَعْدُ:\n",
]

COMPLETE = [
    # The shared fixture: no sign-off formula, ends on the signer's title.
    LETTER,
    # Common sign-offs other than the eval template's.
    "تحية طيبة وبعد،\nنفيدكم بقبول طلبكم المشار إليه أعلاه\nوتفضلوا بقبول فائق الاحترام والتقدير",
    "السلام عليكم ورحمة الله وبركاته، وبعد:\nنأمل الاطلاع وإفادتنا بما ترونه مناسباً حيال ذلك\n"
    "شاكرين لكم حسن تعاونكم\nمدير الإدارة",
    "وبعد:\nنحيطكم علماً بأنه تم اعتماد الجدول الزمني المرفق للمشروع لدى الإدارة\n"
    "والسلام عليكم ورحمة الله وبركاته",
    "وبعد،\nفنأمل التكرم بالاطلاع والتوجيه بما ترونه مناسباً\nهذا وبالله التوفيق",
    # No formula, body ends with a full stop, then a signature block.
    "وبعد:\nنفيدكم بأنه تم تسجيل طلبكم برقم ٤٥٥١ وسيتم التواصل معكم قريباً.\n\n"
    "رئيس قسم الخدمات\nأ. سارة بنت محمد العنزي",
    # Not a letter body at all: forms and English text are not judged.
    "نموذج طلب إجازة\nاسم الموظف: ____________\nنوع الإجازة: اعتيادية / اضطرارية / مرضية",
    "Dear Sir,\nPlease find attached the documents requested in your letter of",
]


@pytest.mark.parametrize("text", CUT_OFF)
def test_letters_cut_before_the_sign_off_are_flagged(text: str) -> None:
    scan = scan_for_truncation(text)
    assert scan.truncated, text
    assert "mid-sentence" in scan.describe()


@pytest.mark.parametrize("text", COMPLETE)
def test_complete_letters_and_non_letters_are_not_flagged(text: str) -> None:
    assert not scan_for_truncation(text).truncated, text


def test_a_sign_off_in_the_body_still_counts_after_a_cut_signature() -> None:
    # The signature block was lost, but the body and its sign-off are whole.
    text = "وبعد:\nنفيدكم بأنه تمت الموافقة على طلبكم\nوتقبلوا تحياتنا"
    scan = scan_for_truncation(text)
    assert scan.has_opening
    assert scan.has_sign_off
    assert not scan.truncated
