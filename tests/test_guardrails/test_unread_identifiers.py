"""Identifier fields whose value OCR garbled past recognition (README 5.5 and 5.7).

The garbled lines below are real Tesseract and mawshor output from the scanned evals
(scn-008, scn-009). The clean lines are the forms those scans were printed from.
"""

import pytest

from muaqqib.guardrails.unread_identifiers import scan_for_unread_identifiers

GARBLED = [
    # Arabic-Indic IBAN read as a mix of digits and letters.
    ("رقفم الآيبان: ٩٥٤٤٩٩٥٩٥٥٥٩و٨٩٩٩٩٩٩و$٩٩٨٨٩وكهما", "iban"),
    # "SA" read as "58": a plausible digit run that no validator accepts.
    ("رقم الآيبان: 580320187645964886701330", "iban"),
    # A VAT number split into groups in the wrong order.
    ("الرقم الضريبي: ٠٨٩٤٣ ٣٧٨٤٠ ٣٧٠٤٥٠٢", "vat"),
    # A national ID with letters where digits were.
    ("رقم الهوية الوطنية: ١٨١٥١٢٢ه٢٨", "national_id"),
    ("رقم السجل التجاري: ٢٠٥٠٣٣٥ؤ٤٩١", "commercial_registration"),
    ("رقم الإقامة: 2O47719I53", "iqama"),
]


@pytest.mark.parametrize(("line", "kind"), GARBLED)
def test_garbled_identifier_field_is_reported(line: str, kind: str) -> None:
    scan = scan_for_unread_identifiers(f"نموذج طلب إصدار شهادة راتب\n{line}\nالتوقيع:", [])
    assert scan.found
    assert scan.unread == (kind,)
    assert scan.lines == (line,)
    assert kind in scan.describe()


@pytest.mark.parametrize(
    ("line", "extracted"),
    [
        ("رقم الهوية الوطنية: ١٥٠٩٧٧١٠٩١", "1509771091"),
        ("رقم السجل التجاري: 7001531929", "٧٠٠١٥٣١٩٢٩"),
        ("الرقم الضريبي: 370450378408943", "370450378408943"),
        # Spaces inside the printed IBAN, none in the extracted value.
        ("رقم الآيبان: SA96 2004 4086 5983 4414 3617", "SA9620044086598344143617"),
        # A misread digit is still a read value: the checksum handles it, not this check.
        ("رقم الهوية الوطنية: ١٥٠٩٧٧١٠٩٢", "1509771092"),
        # Prose that mentions the register and carries the number.
        ("بالإشارة إلى المنشأة ذات السجل التجاري رقم ٢٠٥٠٤٥٥٧٠٣، نفيدكم", "2050455703"),
    ],
)
def test_read_identifier_field_is_not_reported(line: str, extracted: str) -> None:
    assert not scan_for_unread_identifiers(line, [extracted]).found


@pytest.mark.parametrize(
    "text",
    [
        # Labels as words in a list of documents to attach, with no value after them.
        "المرفقات المطلوبة:\n١- صورة الهوية الوطنية\n٢- شهادة التسجيل الضريبي\n٣- صورة الإقامة",
        # A short number after the label is a list position or a count, not an identifier.
        "رقم الآيبان: (٢)",
        # A blank form.
        "رقم الهوية الوطنية: ____________\nرقم الآيبان: ____________",
        "",
    ],
)
def test_labels_without_a_value_are_not_judged(text: str) -> None:
    assert not scan_for_unread_identifiers(text, []).found


def test_only_the_unread_field_is_reported() -> None:
    text = "رقم الهوية الوطنية: 1815122328\nرقم الآيبان: 580320187645964886701330"
    scan = scan_for_unread_identifiers(text, ["1815122328"])
    assert scan.unread == ("iban",)
