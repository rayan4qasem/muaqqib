"""The LangGraph state machine and the one function every entry point calls.

::

    START → ingest ─┬─→ extract ─┬─→ decide → act → report → END
                    └── error ───┴──────────────────↗

LangGraph owns the state and the transitions; every decision is in
:mod:`muaqqib.agent.decision` and every side effect in :mod:`muaqqib.tools`.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from muaqqib.agent.nodes import AgentDeps, AgentNodes
from muaqqib.agent.state import AgentReport, AgentState
from muaqqib.config import Settings
from muaqqib.extraction.base import Extractor
from muaqqib.extraction.claude import ClaudeExtractor
from muaqqib.extraction.rules import RuleExtractor
from muaqqib.guardrails.confidence import ConfidenceGate
from muaqqib.ingest.arabic_ocr import OnnxArabicOcr, RoutedOcr
from muaqqib.ingest.loader import LoadedDocument, load_bytes, load_document
from muaqqib.ingest.ocr import ClaudeVisionOcr, OcrEngine, TesseractOcr
from muaqqib.llm import AnthropicClient, BudgetedClient, LLMClient, TokenBudget
from muaqqib.observability.langfuse import make_tracer
from muaqqib.storage.db import Store
from muaqqib.tools.registry import ToolOutcome

OcrChoice = Literal["auto", "claude", "tesseract", "arabic"]


def _continue_or_report(next_node: str) -> Any:
    def route(state: AgentState) -> str:
        return "report" if state.get("error") else next_node

    return route


def build_graph(deps: AgentDeps) -> Any:
    """Compile the agent graph for ``deps``."""
    nodes = AgentNodes(deps)
    graph = StateGraph(AgentState)
    for name, node in (
        ("ingest", nodes.ingest),
        ("extract", nodes.extract),
        ("decide", nodes.decide),
        ("act", nodes.act),
        ("report", nodes.report),
    ):
        graph.add_node(name, deps.tracer.node(name, node) if deps.tracer else node)
    graph.add_edge(START, "ingest")
    graph.add_conditional_edges("ingest", _continue_or_report("extract"), ["extract", "report"])
    graph.add_conditional_edges("extract", _continue_or_report("decide"), ["decide", "report"])
    graph.add_edge("decide", "act")
    graph.add_edge("act", "report")
    graph.add_edge("report", END)
    return graph.compile()


def run_agent(source: LoadedDocument, deps: AgentDeps, store: Store | None = None) -> AgentReport:
    """Run one document through the graph; store the run if a store is given."""
    state: AgentState = {
        "run_id": uuid.uuid4().hex,
        "started_at": datetime.now(UTC),
        "source": source,
        "steps": [],
        "tool_calls": [],
    }
    graph = build_graph(deps)
    if deps.tracer is None:
        final = graph.invoke(state)
    else:
        with deps.tracer.run(state["run_id"], source.name) as finish:
            final = graph.invoke(state)
            finish(final["report"])
    report: AgentReport = final["report"]
    if store is not None:
        outcomes: list[ToolOutcome] = final.get("outcomes", [])
        store.save_run(
            run_id=report.run_id,
            trace=report.trace,
            report=report,
            tool_results=[(o.tool, o.result) for o in outcomes if o.result is not None],
        )
    return report


def process_file(path: Path, deps: AgentDeps, store: Store | None = None) -> AgentReport:
    """Load ``path`` and run the agent on it.

    Raises:
        UnsupportedDocumentError: If the file is empty, too large or unreadable.
        OSError: If the file cannot be read.
    """
    return run_agent(load_document(path), deps, store)


def process_text(
    text: str, deps: AgentDeps, store: Store | None = None, name: str = "text"
) -> AgentReport:
    """Run the agent on document text given directly.

    Raises:
        UnsupportedDocumentError: If the text is empty.
    """
    return run_agent(load_bytes(text.encode("utf-8"), name), deps, store)


class MissingApiKeyError(RuntimeError):
    """A model was requested but ``ANTHROPIC_API_KEY`` is not set."""


def routed_ocr(settings: Settings) -> RoutedOcr:
    """Both OCR engines, with the fine-tuned recognizer as main text when one is set."""
    if settings.ocr_recognizer is None:
        return RoutedOcr()
    return RoutedOcr(fine_tuned=OnnxArabicOcr(recognizer=settings.ocr_recognizer))


def make_deps(
    settings: Settings,
    *,
    use_model: bool | None = None,
    ocr: OcrChoice = "auto",
    client: LLMClient | None = None,
    signatory: str | None = None,
) -> AgentDeps:
    """Choose engines for one run.

    ``use_model=None`` means Claude when a key (or ``client``) is available, else the
    rule-based extractor and Tesseract. A fresh :class:`TokenBudget` is made each
    call, so call this once per run.

    Raises:
        MissingApiKeyError: If a model is required and no key or client is available.
    """
    if client is None and settings.anthropic_api_key is not None:
        client = AnthropicClient(settings.anthropic_api_key.get_secret_value())
    wants_model = use_model if use_model is not None else client is not None
    if (wants_model or ocr == "claude") and client is None:
        msg = "ANTHROPIC_API_KEY is not set; run with the rule-based extractor instead"
        raise MissingApiKeyError(msg)
    budgeted = BudgetedClient(client, TokenBudget(settings.max_tokens_per_run)) if client else None
    extractor: Extractor = (
        ClaudeExtractor(budgeted, settings.model) if wants_model and budgeted else RuleExtractor()
    )
    engine: OcrEngine = (
        ClaudeVisionOcr(budgeted, settings.model)
        if budgeted is not None and (ocr == "claude" or (ocr == "auto" and wants_model))
        else routed_ocr(settings)
        if ocr == "arabic" or (ocr == "auto" and OnnxArabicOcr.available())
        else TesseractOcr()
    )
    return AgentDeps(
        extractor=extractor,
        ocr=engine,
        gate=ConfidenceGate(settings.review_threshold),
        signatory=signatory,
        tracer=make_tracer(settings),
    )
