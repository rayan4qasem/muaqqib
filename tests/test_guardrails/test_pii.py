from muaqqib.guardrails.pii import contains_pii, redact, redact_data
from tests.fakes import CR, IBAN, IQAMA, NATIONAL_ID, VAT


def test_masks_ids_in_both_numeral_systems_and_keeps_business_numbers() -> None:
    text = f"المالك هويته رقم ١٠٩٣٨٤٧٢٦٥ والعامل إقامته {IQAMA}، الرقم الضريبي {VAT} والحساب {IBAN}"
    masked = redact(text)
    assert "١٠٩٣٨٤٧٢٦٥" not in masked
    assert IQAMA not in masked
    assert IBAN not in masked
    assert "[national_id …65]" in masked
    assert "[iqama …32]" in masked
    assert "[iban …45]" in masked
    assert VAT in masked


def test_spaced_iban_mistyped_id_and_no_false_positive_on_longer_runs() -> None:
    assert redact("SA88 8000 0123 4567 8901 2345") == "[iban …45]"
    mistyped = NATIONAL_ID[:-1] + "0"  # fails the checksum, still somebody's ID
    assert redact(mistyped) == "[national_id …60]"
    assert redact("REF-2024/117 و 12345678901234") == "REF-2024/117 و 12345678901234"
    assert redact("رقم 3001234567") == "رقم 3001234567"  # neither ID nor Iqama prefix


def test_commercial_registration_starting_with_1_is_over_masked_on_purpose() -> None:
    # A CR such as 1010456789 is indistinguishable from an ID by shape alone.
    assert redact(CR) == "[national_id …89]"
    assert contains_pii(CR)
    assert not contains_pii("بدون أرقام")


def test_redact_data_walks_nested_structures() -> None:
    data = {"a": [NATIONAL_ID, {"b": (IQAMA,)}], "n": 3, "raw": b"1093847265", "none": None}
    assert redact_data(data) == {
        "a": ["[national_id …65]", {"b": ["[iqama …32]"]}],
        "n": 3,
        "raw": b"1093847265",
        "none": None,
    }
