"""Arabic text utilities for administrative documents. Pure functions, no LLM.

Example:
    >>> from muaqqib.arabic import (
    ...     add_days, find_ltr_segments, normalize, parse_hijri, to_gregorian,
    ...     validate_national_id,
    ... )
    >>> letter = "بالإشارة إلى خطابكم رقم REF-2024/117 وتاريخ ١٤٤٧/٠٦/١٥هـ"
    >>> normalize("مُعَقِّب").normalized
    'معقب'
    >>> [s.text for s in find_ltr_segments(letter)]
    ['REF-2024/117']
    >>> deadline = add_days(to_gregorian(parse_hijri("١٤٤٧/٠٦/١٥هـ")), 15)
    >>> deadline.act_by, deadline.is_exact
    (datetime.date(2025, 12, 21), True)
    >>> validate_national_id("١٢٣٤٥٦٧٨٩٨").failure
    <Failure.BAD_CHECKSUM: 'bad_checksum'>
"""

from muaqqib.arabic._types import Span
from muaqqib.arabic.bidi import (
    Direction,
    Segment,
    base_direction,
    char_direction,
    find_ltr_segments,
    isolate_ltr_segments,
    strip_bidi_controls,
)
from muaqqib.arabic.dates import (
    Calendar,
    DateResolution,
    Deadline,
    HijriBasis,
    HijriDate,
    HijriRangeError,
    Uncertainty,
    add_days,
    add_gregorian_months,
    add_hijri_months,
    hijri_month_length,
    parse_gregorian,
    parse_hijri,
    to_gregorian,
    to_hijri,
)
from muaqqib.arabic.identifiers import (
    Failure,
    IdentifierKind,
    ValidationResult,
    identify,
    is_unified_number,
    luhn_check_digit,
    validate_commercial_registration,
    validate_iban,
    validate_iqama,
    validate_national_id,
    validate_vat,
)
from muaqqib.arabic.normalize import (
    DISPLAY_SAFE,
    MATCHING,
    DigitMode,
    NormalizationOptions,
    NormalizedText,
    equivalent,
    find_all,
    normalize,
    normalize_for_matching,
    strip_diacritics,
    strip_tatweel,
    to_arabic_indic_digits,
    to_western_digits,
)

__all__ = [
    "DISPLAY_SAFE",
    "MATCHING",
    "Calendar",
    "DateResolution",
    "Deadline",
    "DigitMode",
    "Direction",
    "Failure",
    "HijriBasis",
    "HijriDate",
    "HijriRangeError",
    "IdentifierKind",
    "NormalizationOptions",
    "NormalizedText",
    "Segment",
    "Span",
    "Uncertainty",
    "ValidationResult",
    "add_days",
    "add_gregorian_months",
    "add_hijri_months",
    "base_direction",
    "char_direction",
    "equivalent",
    "find_all",
    "find_ltr_segments",
    "hijri_month_length",
    "identify",
    "is_unified_number",
    "isolate_ltr_segments",
    "luhn_check_digit",
    "normalize",
    "normalize_for_matching",
    "parse_gregorian",
    "parse_hijri",
    "strip_bidi_controls",
    "strip_diacritics",
    "strip_tatweel",
    "to_arabic_indic_digits",
    "to_gregorian",
    "to_hijri",
    "to_western_digits",
    "validate_commercial_registration",
    "validate_iban",
    "validate_iqama",
    "validate_national_id",
    "validate_vat",
]
