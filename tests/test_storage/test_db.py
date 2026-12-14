from pathlib import Path

from muaqqib.agent.graph import process_text
from muaqqib.agent.nodes import AgentDeps
from muaqqib.extraction import RuleExtractor
from muaqqib.storage.db import Store
from tests.fakes import LETTER, NATIONAL_ID


def test_runs_and_deadlines_survive_a_new_store_object(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "muaqqib.sqlite3"
    store = Store(path)
    first = process_text(LETTER, AgentDeps(extractor=RuleExtractor()), store, name="a.txt")
    second = process_text(
        LETTER.replace("خمسة عشر يوماً", "سبعة أيام"),
        AgentDeps(extractor=RuleExtractor()),
        store,
        name="b.txt",
    )

    reopened = Store(path)
    runs = reopened.recent_runs()
    assert [r.run_id for r in runs] == [second.run_id, first.run_id]
    assert runs[0].source_name == "b.txt"
    assert runs[0].outcome == str(second.outcome)
    assert [d.act_by.isoformat() for d in reopened.deadlines()] == ["2025-12-13", "2025-12-21"]
    assert [d.act_by.isoformat() for d in reopened.deadlines(upcoming_from="2025-12-15")] == [
        "2025-12-21"
    ]

    stored = reopened.get_report(first.run_id)
    assert stored is not None
    assert stored["run_id"] == first.run_id
    assert NATIONAL_ID not in str(stored["trace"])  # the trace is redacted
    assert "١٠٩٣٨٤٧٢٦٥" not in str(stored["trace"])
    assert reopened.get_report("missing") is None


def test_processing_a_letter_again_does_not_duplicate_its_deadline(tmp_path: Path) -> None:
    store = Store(tmp_path / "muaqqib.sqlite3")
    for _ in range(3):
        process_text(LETTER, AgentDeps(extractor=RuleExtractor()), store, name="a.txt")
    assert len(store.recent_runs()) == 3
    assert [d.act_by.isoformat() for d in store.deadlines()] == ["2025-12-21"]
