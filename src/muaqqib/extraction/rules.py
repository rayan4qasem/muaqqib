"""A deterministic, LLM-free extractor built from regular expressions.

It exists for two reasons. It is the **baseline** the Claude extractor must beat in
the evals, and it lets the whole pipeline (validation, metrics, failure analysis,
the CI regression gate) run without an API key.

It knows the conventions of Saudi official letters (الرقم / التاريخ / الموضوع
headers, إشارة إلى خطابكم رقم ..., خلال خمسة عشر يوماً) and nothing else. It cannot
read intent, so it never suspects prompt injection and its action list is a crude
sentence filter. Those gaps are deliberate: they are what the evals should show.
"""

from __future__ import annotations

import re
import time
from typing import Final

from muaqqib.arabic.dates import Calendar
from muaqqib.arabic.identifiers import IdentifierKind
from muaqqib.arabic.normalize import normalize_for_matching, to_western_digits
from muaqqib.extraction.base import ExtractorOutput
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

_REFERENCE: Final = re.compile(r"^\s*(?:الرقم|رقم الخطاب|رقم الصادر)\s*[:\uff1a]\s*(\S+)", re.M)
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
_TYPE_CUES: Final = (
    (DocumentType.FORM, ("نموذج", "استمارة")),
    (DocumentType.CIRCULAR, ("تعميم",)),
    (DocumentType.OFFICIAL_REQUEST, ("نأمل تزويدنا", "نرجو تزويدنا", "يرجى تزويدنا", "استكمال")),
    (DocumentType.NOTIFICATION, ("إشعار", "اشعار", "إخطار", "نحيطكم علما", "نفيدكم")),
    (DocumentType.OFFICIAL_REQUEST, ("نأمل", "نرجو", "يرجى")),
)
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


def _deadline_matches(text: str) -> list[tuple[re.Match[str], int | None]]:
    found: list[tuple[re.Match[str], int | None]] = [
        (m, _words_to_days(m.group(1), m.group(2))) for m in _DAYS.finditer(text)
    ]
    found.extend((m, _DUAL_DAYS[normalize_for_matching(m.group(1))]) for m in _DUAL.finditer(text))
    return sorted(found, key=lambda pair: pair[0].start())


def _find_deadlines(text: str, dates: list[DateMention]) -> list[DeadlineMention]:
    deadlines: list[DeadlineMention] = []
    for match, days in _deadline_matches(text):
        sentence_end = text.find(".", match.end())
        window = text[match.start() : sentence_end if sentence_end != -1 else match.end() + 80]
        normalized = normalize_for_matching(window)
        if "استلام" in normalized or "ابلاغ" in normalized or "تبليغ" in normalized:
            basis = DeadlineBasis.RECEIPT
        elif "تاريخه" in normalized or "تاريخ هذا" in normalized:
            basis = DeadlineBasis.ISSUE_DATE
        else:
            basis = DeadlineBasis.OTHER
        deadlines.append(
            DeadlineMention(text=match.group(0), days=days, due_date=None, counts_from=basis)
        )
    deadlines.extend(
        DeadlineMention(
            text=mention.text, days=None, due_date=mention, counts_from=DeadlineBasis.OTHER
        )
        for mention in dates
        if mention.role is DateRole.DEADLINE
    )
    return deadlines


def _find_identifiers(text: str, western: str) -> list[IdentifierMention]:
    found: list[IdentifierMention] = []
    for match in _IBAN.finditer(western.upper()):
        found.append(
            IdentifierMention(kind=IdentifierKind.IBAN, value=text[match.start() : match.end()])
        )
    for match in _DIGITS.finditer(western):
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
    """Return the type and whether a cue (rather than the fallback) decided it."""
    normalized = normalize_for_matching(text)
    for doc_type, cues in _TYPE_CUES:
        if any(normalize_for_matching(cue) in normalized for cue in cues):
            return doc_type, True
    return DocumentType.CORRESPONDENCE, False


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
        identifiers = _find_identifiers(text, western)
        issuing_body = _issuing_body(lines)
        actions = [s.strip() for s in re.split(r"[.\n]", text) if _ACTION_CUE.search(s)]
        language = _language(text)
        document_type, cued = _document_type(text)
        payload = ExtractionPayload(
            document_type=document_type,
            issuing_body=issuing_body,
            recipient=recipient.group(1) if recipient else None,
            reference_number=reference.group(1) if reference else None,
            related_reference=related.group(1) if related else None,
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
                reference_number=FOUND if reference else MISSING,
                dates=FOUND if any(d.role is DateRole.ISSUE for d in dates) else MISSING,
                deadlines=FOUND,
                identifiers=FOUND,
            ),
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return ExtractorOutput(payload=payload, usage=Usage(), latency_ms=latency_ms, calls=0)
