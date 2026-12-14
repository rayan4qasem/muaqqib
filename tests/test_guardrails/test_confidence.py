import pytest

from muaqqib.guardrails.confidence import ConfidenceGate, overall


def test_gate_threshold_is_inclusive_and_missing_fields_fail() -> None:
    gate = ConfidenceGate(0.7)
    assert gate.allows({"dates": 0.7}, "dates")
    assert not gate.allows({}, "dates")


def test_weakest_and_bad_inputs() -> None:
    gate = ConfidenceGate()
    assert gate.weakest({"a": 0.9, "b": 0.4}, ["a", "b", "c"]) == ("c", 0.0)
    with pytest.raises(ValueError, match="no fields"):
        gate.weakest({"a": 1.0}, [])
    with pytest.raises(ValueError, match="between 0 and 1"):
        ConfidenceGate(1.5)


def test_overall() -> None:
    assert overall({}) == 0.0
    assert overall({"a": 1.0, "b": 0.5, "c": 0.6}) == 0.7
