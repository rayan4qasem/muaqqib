"""Run the agent over every text document of the eval set: invariants, not scores."""

import json
from pathlib import Path

import pytest

from muaqqib.agent.graph import process_file
from muaqqib.agent.nodes import AgentDeps
from muaqqib.extraction import RuleExtractor
from muaqqib.schemas.trace import Outcome

DATASET = Path(__file__).resolve().parents[2] / "evals" / "dataset"
LABELS = [json.loads(line) for line in (DATASET / "labels.jsonl").read_text("utf-8").splitlines()]
TEXT_CASES = [label for label in LABELS if label["file"].endswith(".txt")]


def test_there_are_enough_text_cases() -> None:
    assert len(TEXT_CASES) >= 90


@pytest.mark.parametrize("label", TEXT_CASES, ids=[label["id"] for label in TEXT_CASES])
def test_agent_invariants(label: dict[str, object]) -> None:
    report = process_file(DATASET / str(label["file"]), AgentDeps(extractor=RuleExtractor()))
    assert report.outcome is not Outcome.FAILED
    assert report.decision is not None
    assert report.document is not None
    assert report.filing is not None  # every document is filed
    # Escalated exactly when the decision found a reason, and never silently.
    assert (report.escalation is not None) == report.decision.escalate
    if report.escalation is not None:
        assert report.escalation.reasons
    # A deadline the agent was unsure of is never stored as confirmed.
    for entry in report.deadlines:
        if not entry.is_exact:
            assert entry.status == "needs_confirmation"
    # Drafts are drafts.
    if report.reply is not None:
        assert report.reply.status == "draft"
    assert report.trace.totals.tool_calls == len(report.trace.tool_calls)
