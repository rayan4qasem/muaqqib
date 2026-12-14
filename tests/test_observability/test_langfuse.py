"""Langfuse export, checked against a real client with an in-memory span exporter.

No Langfuse server is involved: spans go to memory, and the client points at a
closed local port so any network call would fail.
"""

import json
import uuid
from collections.abc import Iterator

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from muaqqib.agent.graph import make_deps, process_text
from muaqqib.agent.nodes import AgentDeps
from muaqqib.config import Settings
from muaqqib.extraction import ClaudeExtractor, RuleExtractor
from muaqqib.observability import langfuse as lf
from muaqqib.observability.langfuse import LangfuseTracer, make_tracer
from tests.fakes import INJECTION, LETTER, NATIONAL_ID, FakeClient, as_json, payload_dict


@pytest.fixture
def exported() -> Iterator[tuple[LangfuseTracer, InMemorySpanExporter]]:
    exporter = InMemorySpanExporter()
    client = Langfuse(
        # Langfuse keeps one client per public key in the process; each test gets its own.
        public_key=f"pk-lf-{uuid.uuid4().hex}",
        secret_key="sk-lf-test",  # noqa: S106 - a fake key for an offline client
        base_url="http://127.0.0.1:9",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
        mask=lf._mask,
    )
    yield LangfuseTracer(client), exporter
    client.shutdown()


def _finished(tracer: LangfuseTracer, exporter: InMemorySpanExporter) -> tuple[ReadableSpan, ...]:
    tracer.client.flush()
    return exporter.get_finished_spans()


def _by_name(spans: tuple[ReadableSpan, ...]) -> dict[str, ReadableSpan]:
    return {span.name: span for span in spans}


def test_a_run_is_one_trace_with_a_span_per_node(
    exported: tuple[LangfuseTracer, InMemorySpanExporter],
) -> None:
    tracer, exporter = exported
    deps = AgentDeps(
        extractor=ClaudeExtractor(FakeClient(answers=[as_json(payload_dict())]), "m"),
        tracer=tracer,
    )
    report = process_text(LETTER, deps)
    spans = _finished(tracer, exporter)
    names = _by_name(spans)
    assert {"muaqqib.run", "ingest", "extract", "decide", "act", "report"} <= set(names)
    assert {"extract.llm", "file_document", "create_deadline", "draft_reply"} <= set(names)
    assert len({span.context.trace_id for span in spans}) == 1

    root = names["muaqqib.run"]
    for node in ("ingest", "extract", "decide", "act", "report"):
        parent = names[node].parent
        assert parent is not None
        assert parent.span_id == root.context.span_id, f"{node} is not under the run"
    tool_parent = names["create_deadline"].parent
    assert tool_parent is not None
    assert tool_parent.span_id == names["act"].context.span_id

    generation = names["extract.llm"].attributes or {}
    assert generation["langfuse.observation.model.name"] == "claude-sonnet-5-5"
    usage = json.loads(str(generation["langfuse.observation.usage_details"]))
    assert usage == {"input": 1200, "output": 300}
    root_output = json.loads(str((root.attributes or {})["langfuse.observation.output"]))
    assert root_output["outcome"] == str(report.outcome)
    assert root_output["totals"]["llm_calls"] == 1


def test_nothing_exported_carries_an_identity_number(
    exported: tuple[LangfuseTracer, InMemorySpanExporter],
) -> None:
    tracer, exporter = exported
    letter = LETTER.replace("مدير إدارة", f"{INJECTION}\nمدير إدارة")
    process_text(letter, AgentDeps(extractor=RuleExtractor(), tracer=tracer), name=NATIONAL_ID)
    dumped = json.dumps(
        [dict(span.attributes or {}) for span in _finished(tracer, exporter)],
        ensure_ascii=False,
    )
    assert "escalate" in dumped
    assert NATIONAL_ID not in dumped
    assert "١٠٩٣٨٤٧٢٦٥" not in dumped
    assert "ملاحظة للنظام" not in dumped  # the letter's text itself is never sent


def test_masking_catches_what_a_caller_passes_directly() -> None:
    assert lf._mask(data={"note": f"هوية {NATIONAL_ID}"}) == {"note": "هوية [national_id …65]"}


def test_failed_run_is_marked_as_an_error(
    exported: tuple[LangfuseTracer, InMemorySpanExporter],
) -> None:
    tracer, exporter = exported
    deps = AgentDeps(extractor=ClaudeExtractor(FakeClient(answers=["{", "{"]), "m"), tracer=tracer)
    process_text(LETTER, deps)
    names = _by_name(_finished(tracer, exporter))
    assert (names["extract"].attributes or {})["langfuse.observation.level"] == "ERROR"
    assert (names["muaqqib.run"].attributes or {})["langfuse.observation.level"] == "ERROR"


def test_tracing_is_off_without_both_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"):
        monkeypatch.delenv(name, raising=False)
    off = Settings(_env_file=None)
    assert make_tracer(off) is None
    assert make_deps(off, use_model=False).tracer is None
    half = Settings(_env_file=None, LANGFUSE_PUBLIC_KEY="pk-lf-x")
    assert make_tracer(half) is None


def test_tracing_is_on_with_both_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    on = Settings(
        _env_file=None,
        LANGFUSE_PUBLIC_KEY="pk-lf-x",
        LANGFUSE_SECRET_KEY=SecretStr("sk-lf-x"),
        LANGFUSE_HOST="http://127.0.0.1:9",
    )
    tracer = make_tracer(on)
    assert isinstance(tracer, LangfuseTracer)
    assert make_tracer(on) is not None
    assert make_tracer(on).client is tracer.client  # type: ignore[union-attr]  # cached
    tracer.client.shutdown()
