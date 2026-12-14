"""A small, provider-neutral seam around the Claude API.

Everything that talks to a model goes through :class:`LLMClient`. That keeps three
things possible that matter for an evaluated system:

* **Tests never need a key.** :class:`ReplayClient` serves recorded responses
  ("cassettes") keyed by a hash of the request, so CI exercises the real parsing
  and validation code on real model output without network access.
* **Development is cheap.** :class:`RecordingClient` wraps a live client and writes
  every response to the cassette directory, so a repeated request costs nothing.
* **Spend is bounded.** :class:`TokenBudget` enforces the hard per-run token ceiling
  from README section 8 and aborts instead of silently overspending.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

if TYPE_CHECKING:
    from anthropic import Anthropic

ContentBlock = dict[str, Any]
"""One content block in Anthropic wire format (``text``, ``image`` or ``document``)."""


class LLMError(RuntimeError):
    """The model call failed or returned something unusable."""


class BudgetExceededError(LLMError):
    """A run would exceed its hard token budget, so it was stopped."""


class CassetteMissError(LLMError):
    """:class:`ReplayClient` has no recording for a request."""


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """One model call: a system prompt, a single user turn and optional JSON schema."""

    model: str
    system: str
    content: tuple[ContentBlock, ...]
    max_tokens: int = 16_000
    json_schema: dict[str, Any] | None = None
    effort: Literal["low", "medium", "high"] | None = None
    purpose: str = "call"
    """A label for traces and cassette files, e.g. ``"ocr"`` or ``"extract"``."""

    def fingerprint(self) -> str:
        """Return a stable hash of everything that affects the model's answer.

        Large base64 payloads are hashed first so the key stays cheap to compute.
        """
        payload = {
            "model": self.model,
            "system": self.system,
            "content": [_digest_block(block) for block in self.content],
            "max_tokens": self.max_tokens,
            "json_schema": self.json_schema,
            "effort": self.effort,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _digest_block(block: ContentBlock) -> ContentBlock:
    source = block.get("source")
    if isinstance(source, dict) and isinstance(source.get("data"), str):
        data = source["data"].encode("ascii")
        digest = hashlib.sha256(data).hexdigest()
        return {**block, "source": {**source, "data": f"sha256:{digest}"}}
    return block


@dataclass(frozen=True, slots=True)
class Usage:
    """Token counts for one call, as reported by the API."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """All tokens billed for the call."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """What came back: the text, why it stopped, usage and wall-clock latency."""

    text: str
    model: str
    stop_reason: str
    usage: Usage
    latency_ms: float
    replayed: bool = False

    def json(self) -> Any:
        """Parse the text as JSON.

        Raises:
            LLMError: If the model did not return valid JSON.
        """
        try:
            return json.loads(self.text)
        except json.JSONDecodeError as exc:
            msg = f"model did not return valid JSON ({exc.msg} at {exc.pos})"
            raise LLMError(msg) from exc

    def to_record(self) -> dict[str, Any]:
        """Serialize for a cassette file."""
        return {
            "text": self.text,
            "model": self.model,
            "stop_reason": self.stop_reason,
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "cache_read_input_tokens": self.usage.cache_read_input_tokens,
                "cache_creation_input_tokens": self.usage.cache_creation_input_tokens,
            },
            "latency_ms": self.latency_ms,
        }

    @classmethod
    def from_record(cls, record: dict[str, Any], *, replayed: bool = True) -> LLMResponse:
        """Rebuild a response from :meth:`to_record` output."""
        return cls(
            text=str(record["text"]),
            model=str(record["model"]),
            stop_reason=str(record["stop_reason"]),
            usage=Usage(**record.get("usage", {})),
            latency_ms=float(record.get("latency_ms", 0.0)),
            replayed=replayed,
        )


class LLMClient(Protocol):
    """Anything that can answer an :class:`LLMRequest`."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Run one model call."""
        ...


# --- Budget -------------------------------------------------------------------


@dataclass(slots=True)
class TokenBudget:
    """A hard ceiling on tokens spent in one run (README section 8, cost ceiling)."""

    limit: int
    spent: int = 0
    calls: list[tuple[str, Usage]] = field(default_factory=list)

    def check(self, request: LLMRequest) -> None:
        """Refuse a call whose output allowance alone could cross the limit."""
        if self.spent >= self.limit:
            msg = f"token budget exhausted: spent {self.spent} of {self.limit}"
            raise BudgetExceededError(msg)
        if self.spent + request.max_tokens > self.limit:
            msg = (
                f"{request.purpose}: max_tokens {request.max_tokens} could exceed the "
                f"remaining budget of {self.limit - self.spent}"
            )
            raise BudgetExceededError(msg)

    def record(self, purpose: str, usage: Usage) -> None:
        """Add a finished call's usage."""
        self.spent += usage.total_tokens
        self.calls.append((purpose, usage))


@dataclass(slots=True)
class BudgetedClient:
    """Wrap a client so every call is checked against and charged to a budget."""

    inner: LLMClient
    budget: TokenBudget

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Check the budget, call the inner client, then charge the usage."""
        self.budget.check(request)
        response = self.inner.complete(request)
        self.budget.record(request.purpose, response.usage)
        return response


# --- Anthropic ----------------------------------------------------------------


class AnthropicClient:
    """Live calls through the official ``anthropic`` SDK."""

    def __init__(self, api_key: str | None = None, *, client: Anthropic | None = None) -> None:
        """Create a client from an API key, or reuse an SDK client."""
        if client is None:
            from anthropic import Anthropic  # noqa: PLC0415 - keep import cost off the test path

            client = Anthropic(api_key=api_key) if api_key else Anthropic()
        self._client = client

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Send the request and normalize the reply.

        Raises:
            LLMError: On a refusal, a truncated answer or an API error.
        """
        import anthropic  # noqa: PLC0415

        output_config: dict[str, Any] = {}
        if request.json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.json_schema}
        if request.effort is not None:
            output_config["effort"] = request.effort
        started = time.perf_counter()
        try:
            with self._client.messages.stream(
                model=request.model,
                max_tokens=request.max_tokens,
                system=request.system,
                messages=cast(Any, [{"role": "user", "content": list(request.content)}]),
                output_config=cast(Any, output_config) if output_config else anthropic.omit,
            ) as stream:
                message = stream.get_final_message()
        except anthropic.APIStatusError as exc:
            msg = f"{request.purpose}: API error {exc.status_code}: {exc.message}"
            raise LLMError(msg) from exc
        except anthropic.APIConnectionError as exc:
            msg = f"{request.purpose}: could not reach the API: {exc}"
            raise LLMError(msg) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        stop_reason = str(message.stop_reason)
        if stop_reason == "refusal":
            msg = f"{request.purpose}: the model declined the request"
            raise LLMError(msg)
        if stop_reason == "max_tokens":
            msg = f"{request.purpose}: answer truncated at max_tokens={request.max_tokens}"
            raise LLMError(msg)
        text = "".join(block.text for block in message.content if block.type == "text")
        usage = message.usage
        return LLMResponse(
            text=text,
            model=message.model,
            stop_reason=stop_reason,
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_input_tokens=usage.cache_read_input_tokens or 0,
                cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
            ),
            latency_ms=latency_ms,
        )

    def count_tokens(self, model: str, text: str) -> int:
        """Return the input tokens a single user text turn costs (free endpoint)."""
        result = self._client.messages.count_tokens(
            model=model, messages=[{"role": "user", "content": text}]
        )
        return int(result.input_tokens)


# --- Cassettes ----------------------------------------------------------------


def cassette_path(directory: Path, request: LLMRequest) -> Path:
    """Where the recording for ``request`` lives."""
    return directory / f"{request.purpose}-{request.fingerprint()}.json"


class ReplayClient:
    """Serve recorded responses; never touches the network."""

    def __init__(self, directory: Path) -> None:
        """Replay cassettes from ``directory``."""
        self.directory = directory

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return the recorded response for ``request``.

        Raises:
            CassetteMissError: If nothing was recorded for this exact request.
        """
        path = cassette_path(self.directory, request)
        if not path.is_file():
            msg = f"no recording for {request.purpose} request {request.fingerprint()}"
            raise CassetteMissError(msg)
        record = json.loads(path.read_text(encoding="utf-8"))
        return LLMResponse.from_record(record["response"])


class RecordingClient:
    """Replay when a recording exists; otherwise call ``inner`` and record the result."""

    def __init__(self, inner: LLMClient, directory: Path) -> None:
        """Record ``inner``'s responses into ``directory``."""
        self.inner = inner
        self.directory = directory

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Return a recorded response, or make the call and save it."""
        path = cassette_path(self.directory, request)
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse.from_record(record["response"])
        response = self.inner.complete(request)
        self.directory.mkdir(parents=True, exist_ok=True)
        record = {
            "purpose": request.purpose,
            "fingerprint": request.fingerprint(),
            "model": request.model,
            "response": response.to_record(),
        }
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", "utf-8")
        return response


# --- Content helpers ----------------------------------------------------------


def text_block(text: str) -> ContentBlock:
    """A plain text content block."""
    return {"type": "text", "text": text}


def image_block(data: bytes, media_type: str) -> ContentBlock:
    """An inline base64 image block (PNG, JPEG, GIF or WebP)."""
    encoded = base64.standard_b64encode(data).decode("ascii")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": encoded},
    }


def pdf_block(data: bytes) -> ContentBlock:
    """An inline base64 PDF document block."""
    encoded = base64.standard_b64encode(data).decode("ascii")
    return {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": encoded},
    }
