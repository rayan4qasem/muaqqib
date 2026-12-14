import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from muaqqib.llm import (
    AnthropicClient,
    BudgetedClient,
    BudgetExceededError,
    CassetteMissError,
    LLMError,
    LLMRequest,
    LLMResponse,
    RecordingClient,
    ReplayClient,
    TokenBudget,
    Usage,
    cassette_path,
    image_block,
    pdf_block,
    text_block,
)
from tests.fakes import FakeClient


def _request(text: str = "الموضوع: إشعار", **kwargs: Any) -> LLMRequest:
    return LLMRequest(model="claude-sonnet-5-5", system="s", content=(text_block(text),), **kwargs)


def test_fingerprint_is_stable_and_sensitive() -> None:
    assert _request().fingerprint() == _request().fingerprint()
    assert _request().fingerprint() != _request("الموضوع: طلب").fingerprint()
    assert _request().fingerprint() != _request(max_tokens=10).fingerprint()
    # Purpose is a label only; it does not change what the model sees.
    assert _request().fingerprint() == _request(purpose="ocr").fingerprint()


def test_fingerprint_hashes_binary_payloads() -> None:
    a = LLMRequest(model="m", system="s", content=(image_block(b"\x89PNG-a", "image/png"),))
    b = LLMRequest(model="m", system="s", content=(image_block(b"\x89PNG-b", "image/png"),))
    assert a.fingerprint() != b.fingerprint()
    assert pdf_block(b"%PDF")["source"]["media_type"] == "application/pdf"


def test_usage_totals() -> None:
    usage = Usage(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=2, cache_creation_input_tokens=1
    )
    assert usage.total_tokens == 18


def test_response_json_and_round_trip() -> None:
    response = LLMResponse('{"a": 1}', "m", "end_turn", Usage(1, 2), 3.0)
    assert response.json() == {"a": 1}
    again = LLMResponse.from_record(response.to_record())
    assert again.replayed
    assert again.usage == response.usage
    with pytest.raises(LLMError, match="valid JSON"):
        LLMResponse("not json", "m", "end_turn", Usage(), 0.0).json()


def test_budget_refuses_calls_that_could_overspend() -> None:
    budget = TokenBudget(limit=10_000)
    client = BudgetedClient(FakeClient(answers=["a", "b"]), budget)
    client.complete(_request(max_tokens=4_000))
    assert budget.spent == 1500
    with pytest.raises(BudgetExceededError, match="remaining budget"):
        client.complete(_request(max_tokens=9_000))
    budget.spent = 10_000
    with pytest.raises(BudgetExceededError, match="exhausted"):
        client.complete(_request(max_tokens=1))


def test_replay_misses_without_recording(tmp_path: Path) -> None:
    with pytest.raises(CassetteMissError):
        ReplayClient(tmp_path).complete(_request())


def test_recording_client_records_once_then_replays(tmp_path: Path) -> None:
    inner = FakeClient(answers=["الرقم: ٤٧"])
    recorder = RecordingClient(inner, tmp_path / "cassettes")
    first = recorder.complete(_request(purpose="extract"))
    second = recorder.complete(_request(purpose="extract"))
    assert first.text == second.text == "الرقم: ٤٧"
    assert len(inner.requests) == 1
    assert second.replayed
    path = cassette_path(tmp_path / "cassettes", _request(purpose="extract"))
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["purpose"] == "extract"
    assert ReplayClient(tmp_path / "cassettes").complete(_request(purpose="extract")).replayed


class _Stream:
    def __init__(self, message: Any) -> None:
        self.message = message

    def __enter__(self) -> "_Stream":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def get_final_message(self) -> Any:
        return self.message


def _sdk(stop_reason: str = "end_turn", text: str = "{}") -> tuple[Any, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    message = SimpleNamespace(
        stop_reason=stop_reason,
        model="claude-sonnet-5-5",
        content=[
            SimpleNamespace(type="thinking", text=""),
            SimpleNamespace(type="text", text=text),
        ],
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=20,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=None,
        ),
    )

    def stream(**kwargs: Any) -> _Stream:
        calls.append(kwargs)
        return _Stream(message)

    def count_tokens(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return SimpleNamespace(input_tokens=42)

    sdk = SimpleNamespace(messages=SimpleNamespace(stream=stream, count_tokens=count_tokens))
    return sdk, calls


def test_anthropic_client_sends_schema_and_reads_text() -> None:
    sdk, calls = _sdk(text='{"ok": true}')
    client = AnthropicClient(client=sdk)
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    response = client.complete(_request(json_schema=schema, effort="medium"))
    assert response.json() == {"ok": True}
    assert response.usage == Usage(input_tokens=100, output_tokens=20)
    assert calls[0]["output_config"] == {
        "format": {"type": "json_schema", "schema": schema},
        "effort": "medium",
    }
    assert calls[0]["messages"][0]["role"] == "user"
    assert client.count_tokens("m", "مرحبا") == 42


@pytest.mark.parametrize(
    ("stop_reason", "message"), [("refusal", "declined"), ("max_tokens", "truncated")]
)
def test_anthropic_client_rejects_unusable_stops(stop_reason: str, message: str) -> None:
    sdk, _ = _sdk(stop_reason=stop_reason)
    with pytest.raises(LLMError, match=message):
        AnthropicClient(client=sdk).complete(_request())


def test_anthropic_client_builds_sdk_client_lazily() -> None:
    client = AnthropicClient(api_key="sk-test-not-real")
    assert client._client.api_key == "sk-test-not-real"
