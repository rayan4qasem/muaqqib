"""SQLite storage for agent runs and the records their tools produced.

Deliberately small: two tables, JSON columns, one connection per operation so the
store is safe to share between FastAPI worker threads. Traces are stored already
redacted; the full report keeps the extracted document, which is the user's own
data on the user's own disk.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel

from muaqqib.schemas.decision import ToolName
from muaqqib.tools.create_deadline import DeadlineEntry

_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    document_id TEXT,
    source_name TEXT,
    outcome     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    trace       TEXT NOT NULL,
    report      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_records (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL REFERENCES runs(run_id),
    tool        TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    result      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS tool_records_tool ON tool_records(tool);
"""


@dataclass(frozen=True, slots=True)
class RunSummary:
    """One row of the run list."""

    run_id: str
    source_name: str | None
    outcome: str
    created_at: str


class Store:
    """Runs and tool records in one SQLite file."""

    def __init__(self, path: Path) -> None:
        """Open (and create if needed) the database at ``path``."""
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def save_run(
        self,
        *,
        run_id: str,
        trace: BaseModel,
        report: BaseModel,
        tool_results: list[tuple[ToolName, BaseModel]],
    ) -> None:
        """Store a finished run and every tool result it produced, atomically."""
        now = datetime.now(UTC).isoformat()
        data = trace.model_dump(mode="json")
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    data.get("document_id"),
                    data.get("source_name"),
                    str(data.get("outcome")),
                    now,
                    trace.model_dump_json(),
                    report.model_dump_json(),
                ),
            )
            db.executemany(
                "INSERT INTO tool_records (run_id, tool, created_at, result) VALUES (?, ?, ?, ?)",
                [
                    (run_id, str(tool), now, result.model_dump_json())
                    for tool, result in tool_results
                ],
            )

    def get_report(self, run_id: str) -> dict[str, Any] | None:
        """The stored report of a run, as JSON data, or None."""
        with self._connect() as db:
            row = db.execute("SELECT report FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return None if row is None else dict(json.loads(row[0]))

    def recent_runs(self, limit: int = 20) -> list[RunSummary]:
        """The latest runs, newest first."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT run_id, source_name, outcome, created_at FROM runs "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [RunSummary(*row) for row in rows]

    def deadlines(self, *, upcoming_from: str | None = None) -> list[DeadlineEntry]:
        """Every stored deadline entry, soonest first; optionally only from a date on."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT result FROM tool_records WHERE tool = ? ORDER BY id",
                (str(ToolName.CREATE_DEADLINE),),
            ).fetchall()
        # A document processed again yields the same deadlines; keep the latest of each.
        latest = {
            (e.document_id, e.rule, e.source_text, e.act_by): e
            for e in (DeadlineEntry.model_validate_json(row[0]) for row in rows)
        }
        entries = list(latest.values())
        if upcoming_from is not None:
            entries = [e for e in entries if e.latest.isoformat() >= upcoming_from]
        return sorted(entries, key=lambda e: e.act_by)
