"""A deterministic, LLM-free extractor built from regular expressions.

It exists for two reasons. It is the **baseline** the Claude extractor must beat in
the evals, and it lets the whole pipeline (validation, metrics, failure analysis,
the CI regression gate) run without an API key.

It knows the conventions of Saudi official letters (الرقم / التاريخ / الموضوع
headers, إشارة إلى خطابكم رقم ..., خلال خمسة عشر يوماً) and nothing else. A limit
it cannot count (في أقرب وقت ممكن, or a day count OCR garbled) is still reported,
undated, so validation sends the letter to a person instead of dropping it. It cannot
read intent, so it never suspects prompt injection and its action list is a crude
sentence filter. Those gaps are deliberate: they are what the evals should show.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Final

from muaqqib.arabic._types import Span
from muaqqib.arabic.dates import Calendar
from muaqqib.arabic.identifiers import IdentifierKind
from muaqqib.arabic.normalize import normalize, normalize_for_matching, to_western_digits
from muaqqib.extraction.base import ExtractorOutput
from muaqqib.guardrails.truncation import scan_for_truncation
from muaqqib.llm import Usage
from muaqqib.schemas.document import (
    DateMention,
    DateRole,
    DeadlineBasis,
    DeadlineMention,
    DocumentType,
    ExtractionPayload,
    FieldConfidence,
    IdentifierMention,
)

FOUND: Final = 0.85
MISSING: Final = 0.5

# The reference runs to the end of the line and may hold single spaces (م ع/2554/46);
# a wide gap or a second header field on the same line ends it.
_REFERENCE: Final = re.compile(
    r"^[ \t]*(?:الرقم|رقم الخطاب|رقم الصادر)[ \t]*[:\uff1a][ \t]*"
    r"(\S+(?:[ \t]\S+)*?)(?=[ \t]{2,}|[ \t]+(?:التاريخ|الموافق|المرفقات)|[ \t]*$)",
    re.M,
)
_RELATED: Final = re.compile(r"(?:خطابكم|كتابكم|برقيتكم|طلبكم)\s+(?:رقم|ذي الرقم)\s+(\S+)")
_SUBJECT: Final = re.compile(r"^\s*الموضوع\s*[:\uff1a]\s*(.+?)\s*$", re.M)
_RECIPIENT: Final = re.compile(
    r"^\s*(?:المكرم|المكرمة|السادة|سعادة|معالي|فضيلة)\s*[/:]?\s*(.+?)"
    r"\s*(?:حفظه الله|حفظها الله|المحترمين|المحترم|المحترمة|سلمه الله)?\s*$",
    re.M,
)
_DATE: Final = re.compile(
    r"(?<!\d)(\d{4}\s*[/\-]\s*\d{1,2}\s*[/\-]\s*\d{1,2}|\d{1,2}\s*[/\-]\s*\d{1,2}\s*[/\-]\s*\d{4})"
    r"(?!\d)(\s*(?:هـ|ه|م)(?![ء-ي]))?"
)
_TRAILING_PUNCTUATION: Final = ".,:;،؛"
_DIGITS: Final = re.compile(r"(?<![\dA-Z])(\d{15}|\d{10})(?![\dA-Z])")
_IBAN: Final = re.compile(r"SA\d{2}(?:\s?[0-9A-Z]){20}")
_DAYS: Final = re.compile(
    r"(?:خلال|في مدة لا تتجاوز|في موعد لا يتجاوز|مهلة(?: قدرها)?)\s+"
    r"(\(\s*\d+\s*\)|\d+|[\u0621-\u064a]+(?:\s+(?:عشر|عشرة))?)\s*(?:\(\s*\d+\s*\)\s*)?"
    r"(يوما|يوم|ايام|أيام|اسبوعا|أسبوعا|اسبوع|أسبوع|اسابيع|أسابيع)"
)
_DUAL: Final = re.compile(
    r"(?:خلال|مهلة|في مدة لا تتجاوز)\s+"
    r"(يومين|أسبوعين|اسبوعين|أسبوع|اسبوع|شهرين|شهر)(?![\u0621-\u064a])"
)
# Run on normalized text (ا for أ/إ, ه for ة, ي for ى, no diacritics).
# A time limit with no count at all ("as soon as possible"): a person must set it.
_VAGUE: Final = re.compile(
    r"(?:في|ب)\s*(?:اقرب|اسرع)\s+وقت(?:\s+ممكن)?"
    r"|علي\s+وجه\s+السرعه"
    r"|(?:دون|بدون|بلا)\s+تاخير"
)
# "within <one or two words> from the date of ...": a counted limit whose count or
# unit could not be read (OCR damage, a number word the table does not know).
_UNREAD_COUNT: Final = re.compile(r"خلال\s+(?:\S+\s+){1,2}?من\s+تاريخ")
_DUAL_DAYS: Final = {"يومين": 2, "اسبوعين": 14, "اسبوع": 7, "شهرين": 60, "شهر": 30}
_BULLET: Final = re.compile(r"^\s*(?:[-•*▪]|\d{1,2}\s*[-.)])\s*(.+?)\s*$")
_ACTION_CUE: Final = re.compile(r"(?:يرجى|نأمل|نرجو|يتعين|يلزم|نطلب|عليكم (?:سداد|تقديم|مراجعة))")

_NUMBER_WORDS: Final = {
    "يوم": 1,
    "يومين": 2,
    "ثلاثة": 3,
    "ثلاث": 3,
    "اربعة": 4,
    "خمسة": 5,
    "خمس": 5,
    "ستة": 6,
    "سبعة": 7,
    "سبع": 7,
    "ثمانية": 8,
    "عشرة": 10,
    "عشر": 10,
    "خمسة عشر": 15,
    "أربعة عشر": 14,
    "عشرين": 20,
    "خمس عشرة": 15,
    "ثلاثين": 30,
    "ستين": 60,
    "تسعين": 90,
    "اسبوع": 1,
    "اسبوعين": 2,
}
_NUMBER_WORDS_NORMALIZED: Final = {normalize_for_matching(k): v for k, v in _NUMBER_WORDS.items()}
# Type cues, tried in order on normalized text (ا for أ/إ, ه for ة, ي for ى).
# A word starts after a space or punctuation and may carry و/ف/ب/ل and ال.
_W: Final = r"(?:^|(?<=[\s،,.:؛(«\"/]))[وفبل]?(?:ال)?"
_END: Final = r"(?![\u0621-\u064a])"
_TYPE_CUES: Final = (
    (DocumentType.FORM, re.compile(_W + r"(?:نموذج|استماره)" + _END)),
    (DocumentType.CIRCULAR, re.compile(_W + r"تعميم" + _END)),
    (
        DocumentType.OFFICIAL_REQUEST,
        re.compile(r"(?:نامل|نرجو|يرجي)\s+(?:منكم\s+)?تزويدنا|" + _W + r"استكمال" + _END),
    ),
    (
        DocumentType.NOTIFICATION,
        # The noun إشعار / إخطار, not the verb in "سيتم إشعاركم" (we will let you know);
        # "نفيدكم" (we inform you) only when what follows is a decision or sanction.
        re.compile(
            _W + r"(?:اشعار|اخطار)" + _END + r"|نحيطكم\s+علما"
            r"|نفيدكم[^.\n]{0,120}?(?:غرامه|مخالفه|تقرر|ايقاف|الغاء|رفض|سحب|اتخاذ\s+الاجراءات)"
        ),
    ),
    (DocumentType.OFFICIAL_REQUEST, re.compile(_W + r"(?:نامل|نرجو|يرجي)" + _END)),
)
# A form has no outgoing reference until it is filed, so its absence is expected.
ABSENT_AS_EXPECTED: Final = 0.75
_ORG_SKIP: Final = ("المملكة العربية السعودية", "بسم الله")


def _words_to_days(phrase: str, unit: str) -> int | None:
    phrase = normalize_for_matching(phrase).strip("() \t")
    if phrase.isdigit():
        count = int(phrase)
    else:
        found = _NUMBER_WORDS_NORMALIZED.get(phrase)
        if found is None:
            return None
        count = found
    return count * 7 if normalize_for_matching(unit).startswith(("اسبوع", "اسابيع")) else count


def _date_role(line_before: str) -> DateRole:
    context = normalize_for_matching(line_before[-40:])
    if "وتاريخ" in context or "بتاريخ" in context:
        return DateRole.REFERENCE
    if any(cue in context for cue in ("موعد اقصاه", "قبل", "حتى", "موعد لا يتجاوز")):
        return DateRole.DEADLINE
    if "التاريخ" in context or "الموافق" in context:
        return DateRole.ISSUE
    return DateRole.OTHER


def _find_dates(text: str, western: str) -> list[DateMention]:
    mentions: list[DateMention] = []
    for match in _DATE.finditer(western):
        body, suffix = match.group(1), (match.group(2) or "").strip()
        numbers = [int(n) for n in re.split(r"\s*[/\-]\s*", body)]
        year, month, day = numbers if numbers[0] > 31 else numbers[::-1]
        if suffix.startswith("ه"):
            calendar = Calendar.HIJRI
        elif suffix == "م":
            calendar = Calendar.GREGORIAN
        else:
            calendar = Calendar.HIJRI if 1300 <= year < 1600 else Calendar.GREGORIAN
        line_start = western.rfind("\n", 0, match.start()) + 1
        role = _date_role(western[line_start : match.start()])
        verbatim = text[match.start() : match.end()].strip()
        mentions.append(
            DateMention(
                text=verbatim, calendar=calendar, year=year, month=month, day=day, role=role
            )
        )
    return mentions


def _spans(pattern: re.Pattern[str], text: str) -> list[Span]:
    """Matches of a pattern written for normalized text, as spans of ``text``."""
    folded = normalize(text)
    return [
        folded.to_original_span(Span(m.start(), m.end()))
        for m in pattern.finditer(folded.normalized)
    ]


def _deadline_matches(text: str) -> list[tuple[Span, int | None]]:
    """Every counted time limit, as its span and day count (None if unreadable)."""
    found: list[tuple[Span, int | None]] = [
        (Span(m.start(), m.end()), _words_to_days(m.group(1), m.group(2)))
        for m in _DAYS.finditer(text)
    ]
    found.extend(
        (Span(m.start(), m.end()), _DUAL_DAYS[normalize_for_matching(m.group(1))])
        for m in _DUAL.finditer(text)
    )
    found.extend(
        (span, None)
        for span in _spans(_UNREAD_COUNT, text)
        if not any(span.start < s.end and s.start < span.end for s, _ in found)
    )
    return sorted(found, key=lambda pair: pair[0].start)


def _basis(text: str, span: Span) -> DeadlineBasis:
    sentence_end = text.find(".", span.end)
    window = text[span.start : sentence_end if sentence_end != -1 else span.end + 80]
    normalized = normalize_for_matching(window)
    if "استلام" in normalized or "ابلاغ" in normalized or "تبليغ" in normalized:
        return DeadlineBasis.RECEIPT
    if "تاريخه" in normalized or "تاريخ هذا" in normalized:
        return DeadlineBasis.ISSUE_DATE
    return DeadlineBasis.OTHER


def _find_deadlines(text: str, dates: list[DateMention]) -> list[DeadlineMention]:
    deadlines = [
        DeadlineMention(
            text=span.slice(text).strip(), days=days, due_date=None, counts_from=_basis(text, span)
        )
        for span, days in _deadline_matches(text)
    ]
    deadlines.extend(
        DeadlineMention(
            text=mention.text, days=None, due_date=mention, counts_from=DeadlineBasis.OTHER
        )
        for mention in dates
        if mention.role is DateRole.DEADLINE
    )
    if not deadlines:
        # "As soon as possible" is the only limit: a person must set the date. Next to
        # a counted or dated limit it only adds urgency, so it is not a second deadline.
        deadlines.extend(
            DeadlineMention(
                text=span.slice(text).strip(),
                days=None,
                due_date=None,
                counts_from=DeadlineBasis.OTHER,
            )
            for span in _spans(_VAGUE, text)
        )
    return deadlines


def _find_identifiers(
    text: str, western: str, references: Sequence[re.Match[str] | None] = ()
) -> list[IdentifierMention]:
    """IBANs and 10- or 15-digit numbers, except a letter's own or cited reference number.

    A reference such as ``الرقم: ٤٤٧٨٦٢٧٧١٠`` has the length of a commercial
    registration but is not one; reporting it would be a wrong identifier.
    """
    taken = [m.span(1) for m in references if m is not None]
    found: list[IdentifierMention] = []
    for match in _IBAN.finditer(western.upper()):
        found.append(
            IdentifierMention(kind=IdentifierKind.IBAN, value=text[match.start() : match.end()])
        )
    for match in _DIGITS.finditer(western):
        if any(start <= match.start() and match.end() <= end for start, end in taken):
            continue
        digits = match.group(1)
        context = normalize_for_matching(western[max(0, match.start() - 30) : match.start()])
        person = max(context.rfind("هويه"), context.rfind("اقامه"))
        registry = max(
            context.rfind("سجل تجاري"), context.rfind("السجل التجاري"), context.rfind("الموحد")
        )
        if len(digits) == 15:
            kind = IdentifierKind.VAT
        elif registry > person:
            kind = IdentifierKind.COMMERCIAL_REGISTRATION
        elif digits.startswith("1"):
            kind = IdentifierKind.NATIONAL_ID
        elif digits.startswith("2"):
            kind = IdentifierKind.IQAMA
        else:
            kind = IdentifierKind.COMMERCIAL_REGISTRATION
        found.append(IdentifierMention(kind=kind, value=text[match.start() : match.end()]))
    return found


def _reference_value(match: re.Match[str] | None) -> str | None:
    """The captured reference without the sentence punctuation after it (``ت/46/8014.``)."""
    if match is None:
        return None
    return match.group(1).rstrip(_TRAILING_PUNCTUATION) or None


def _issuing_body(lines: list[str]) -> str | None:
    header: list[str] = []
    for line in lines:
        stripped = line.strip()
        if _REFERENCE.match(stripped) or stripped.startswith(("التاريخ", "الموضوع")):
            break
        if stripped and not stripped.startswith(_ORG_SKIP):
            header.append(stripped)
    return header[-1] if header and len(header) <= 4 else None


def _required_documents(lines: list[str]) -> list[str]:
    items: list[str] = []
    in_list = False
    for line in lines:
        normalized = normalize_for_matching(line)
        if any(cue in normalized for cue in ("المستندات", "الوثائق", "ما يلي", "التالية")):
            in_list = True
            continue
        bullet = _BULLET.match(line)
        if in_list and bullet:
            items.append(bullet.group(1))
        elif in_list and line.strip() and items:
            in_list = False
    return items


def _document_type(text: str) -> tuple[DocumentType, bool]:
    """Return the type and whether evidence (rather than the fallback) decided it.

    A letter that opens with its greeting and matches no other type's cue asks for
    nothing and announces no decision: that is correspondence (thanks, invitations,
    acknowledgements), on evidence. Text that is not even a letter falls back to
    correspondence without it.
    """
    normalized = normalize_for_matching(text)
    for doc_type, cue in _TYPE_CUES:
        if cue.search(normalized):
            return doc_type, True
    return DocumentType.CORRESPONDENCE, scan_for_truncation(text).has_opening


def _language(text: str) -> str:
    latin = sum(1 for c in text if "a" <= c.lower() <= "z")
    arabic = sum(1 for c in text if "؀" <= c <= "ۿ")
    if arabic == 0:
        return "en"
    return "mixed" if latin > 0.3 * arabic else "ar"


class RuleExtractor:
    """Regex extraction for the conventions of Saudi official letters."""

    @property
    def name(self) -> str:
        """Extractor label."""
        return "rules"

    def extract(self, text: str) -> ExtractorOutput:
        """Extract with regular expressions. Never calls a model; never fails."""
        started = time.perf_counter()
        western = to_western_digits(text)  # one code point per digit: offsets line up
        lines = text.splitlines()
        reference = _REFERENCE.search(text)
        related = _RELATED.search(text)
        subject = _SUBJECT.search(text)
        recipient = _RECIPIENT.search(text)
        dates = _find_dates(text, western)
        deadlines = _find_deadlines(text, dates)
        identifiers = _find_identifiers(text, western, (reference, related))
        issuing_body = _issuing_body(lines)
        actions = [s.strip() for s in re.split(r"[.\n]", text) if _ACTION_CUE.search(s)]
        language = _language(text)
        document_type, cued = _document_type(text)
        payload = ExtractionPayload(
            document_type=document_type,
            issuing_body=issuing_body,
            recipient=recipient.group(1) if recipient else None,
            reference_number=_reference_value(reference),
            related_reference=_reference_value(related),
            subject=subject.group(1) if subject else None,
            dates=dates,
            deadlines=deadlines,
            identifiers=identifiers,
            required_actions=actions,
            required_documents=_required_documents(lines),
            language="ar" if language == "ar" else "en" if language == "en" else "mixed",
            injection_suspected=False,
            confidence=FieldConfidence(
                document_type=0.75 if cued else MISSING,
                issuing_body=FOUND if issuing_body else MISSING,
                reference_number=FOUND
                if reference
                else ABSENT_AS_EXPECTED
                if document_type is DocumentType.FORM
                else MISSING,
                dates=FOUND if any(d.role is DateRole.ISSUE for d in dates) else MISSING,
                deadlines=FOUND,
                identifiers=FOUND,
            ),
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return ExtractorOutput(payload=payload, usage=Usage(), latency_ms=latency_ms, calls=0)
