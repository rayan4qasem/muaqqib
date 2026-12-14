import pytest

from muaqqib.agent.prompts import available_versions, load_prompt


def test_latest_version_is_default() -> None:
    assert load_prompt("extract").version == available_versions("extract")[-1]
    assert available_versions("ocr") == ["v1"]


def test_ref_ties_text_to_version() -> None:
    prompt = load_prompt("extract", "v1")
    assert prompt.ref == f"extract.v1@{prompt.sha256}"
    assert len(prompt.sha256) == 12
    assert "<document>" in prompt.text


@pytest.mark.parametrize(
    ("name", "version"), [("../etc", None), ("extract", "1"), ("Extract", None)]
)
def test_rejects_malformed_names(name: str, version: str | None) -> None:
    with pytest.raises(ValueError, match="invalid"):
        load_prompt(name, version)


def test_missing_prompts() -> None:
    with pytest.raises(FileNotFoundError):
        load_prompt("extract", "v999")
    with pytest.raises(FileNotFoundError):
        load_prompt("nonexistent")
