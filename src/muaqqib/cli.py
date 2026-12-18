"""The ``muaqqib`` command line (README Phase 5).

::

    muaqqib process letter.pdf                 # run the agent, print what it did
    muaqqib process letter.txt --rules --json  # no model; full report as JSON
    muaqqib extract letter.pdf                 # validated fields only
    muaqqib deadlines --ics deadlines.ics      # everything scheduled so far
    muaqqib runs / muaqqib show <run-id>       # earlier runs
    muaqqib mcp                                # MCP server over stdio
    muaqqib api --port 8000                    # REST API
"""

from __future__ import annotations

import ipaddress
import json
import sys
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import typer

from muaqqib.agent.graph import MissingApiKeyError, make_deps, process_file
from muaqqib.agent.state import AgentReport
from muaqqib.config import Settings, get_settings
from muaqqib.extraction.base import ExtractionError
from muaqqib.extraction.pipeline import extract_file
from muaqqib.ingest.loader import UnsupportedDocumentError
from muaqqib.ingest.ocr import OcrError
from muaqqib.llm import LLMError
from muaqqib.schemas.trace import Outcome
from muaqqib.storage.db import Store
from muaqqib.tools.create_deadline import to_calendar

app = typer.Typer(
    name="muaqqib",
    help="Read Arabic administrative documents, decide what they require, and act on it.",
    no_args_is_help=True,
    add_completion=False,
)

FileArg = Annotated[
    Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="PDF, image or text")
]
RulesOpt = Annotated[
    bool | None,
    typer.Option(
        "--model/--rules",
        help="Force Claude or the rule-based extractor. Default: Claude when a key is set.",
        show_default=False,
    ),
]
OcrOpt = Annotated[
    str, typer.Option(help="OCR engine for scans: auto, claude, tesseract or arabic.")
]


def _ocr(value: str) -> Literal["auto", "claude", "tesseract", "arabic"]:
    if value == "claude":
        return "claude"
    if value == "tesseract":
        return "tesseract"
    if value == "arabic":
        return "arabic"
    if value == "auto":
        return "auto"
    raise typer.BadParameter("must be auto, claude, tesseract or arabic", param_hint="--ocr")


def _store(no_store: bool) -> Store | None:
    return None if no_store else Store(get_settings().db_path)


def _print_report(report: AgentReport) -> None:
    typer.echo(f"Run {report.run_id}: {report.outcome}")
    for line in report.summary:
        typer.echo(f"  {line}")
    if report.decision is not None:
        typer.echo("Why:")
        for line in report.decision.rationale:
            typer.echo(f"  - {line}")
    if report.checklist is not None:
        typer.echo("")
        typer.echo(report.checklist.to_markdown())
    if report.reply is not None:
        typer.echo("")
        typer.echo("--- Draft reply (not sent) ---")
        typer.echo(report.reply.body)
    if report.escalation is not None:
        typer.echo("")
        typer.echo(f"--- Needs a person ({report.escalation.priority}) ---")
        typer.echo(report.escalation.summary)
    totals = report.trace.totals
    cost = "unknown" if totals.cost_usd is None else f"${totals.cost_usd:.4f}"
    typer.echo("")
    typer.echo(
        f"Trace: {totals.llm_calls} LLM call(s), {totals.tool_calls} tool call(s), "
        f"{totals.latency_ms / 1000:.2f}s, {cost}"
    )


@app.command()
def process(  # noqa: PLR0913, PLR0917 - one parameter per CLI option
    path: FileArg,
    model: RulesOpt = None,
    ocr: OcrOpt = "auto",
    signatory: Annotated[
        str | None, typer.Option(help="Name and title to sign the drafted reply with.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the full report as JSON.")] = False,
    trace: Annotated[
        Path | None, typer.Option(help="Also write the (redacted) run trace to this file.")
    ] = None,
    ics: Annotated[
        Path | None, typer.Option(help="Also write the deadlines as an iCalendar file.")
    ] = None,
    no_store: Annotated[bool, typer.Option("--no-store", help="Do not save the run.")] = False,
) -> None:
    """Run the agent on one document: extract, decide, act, report."""
    try:
        deps = make_deps(get_settings(), use_model=model, ocr=_ocr(ocr), signatory=signatory)
        report = process_file(path, deps, _store(no_store))
    except MissingApiKeyError as exc:
        typer.echo(f"error: {exc} (use --rules, and --ocr tesseract for scans)", err=True)
        raise typer.Exit(2) from exc
    except (UnsupportedDocumentError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    if as_json:
        sys.stdout.write(report.model_dump_json(indent=2) + "\n")
    else:
        _print_report(report)
    if trace is not None:
        trace.write_text(report.trace.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if ics is not None and report.deadlines:
        ics.write_text(to_calendar(report.deadlines), encoding="utf-8")
    if report.outcome in (Outcome.FAILED, Outcome.BUDGET_EXCEEDED):
        raise typer.Exit(1)


@app.command()
def extract(path: FileArg, model: RulesOpt = None, ocr: OcrOpt = "auto") -> None:
    """Extract and validate fields only; print the document as JSON."""
    settings = get_settings()
    try:
        deps = make_deps(settings, use_model=model, ocr=_ocr(ocr))
        run = extract_file(path, deps.extractor, deps.ocr, settings.review_threshold)
    except MissingApiKeyError as exc:
        typer.echo(f"error: {exc} (use --rules)", err=True)
        raise typer.Exit(2) from exc
    except (ExtractionError, OcrError, LLMError, UnsupportedDocumentError, OSError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    sys.stdout.write(run.document.model_dump_json(indent=2) + "\n")


@app.command()
def deadlines(
    upcoming_from: Annotated[
        str | None, typer.Option("--from", help="Only deadlines on or after YYYY-MM-DD.")
    ] = None,
    ics: Annotated[Path | None, typer.Option(help="Write them as an iCalendar file.")] = None,
) -> None:
    """List the deadlines stored by earlier runs, soonest first."""
    if upcoming_from is not None:
        try:
            date.fromisoformat(upcoming_from)
        except ValueError as exc:
            raise typer.BadParameter("use YYYY-MM-DD", param_hint="--from") from exc
    entries = Store(get_settings().db_path).deadlines(upcoming_from=upcoming_from)
    if not entries:
        typer.echo("No deadlines stored yet.")
    for entry in entries:
        when = entry.act_by.isoformat() if entry.is_exact else f"{entry.act_by}..{entry.latest}"
        hijri = f" ({entry.act_by_hijri})" if entry.act_by_hijri else ""
        typer.echo(f"{when}{hijri}  [{entry.status}]  {entry.title}")
    if ics is not None:
        ics.write_text(to_calendar(entries), encoding="utf-8")


@app.command()
def runs(limit: Annotated[int, typer.Option(min=1, max=500)] = 20) -> None:
    """List recent runs, newest first."""
    for run in Store(get_settings().db_path).recent_runs(limit):
        typer.echo(f"{run.created_at}  {run.run_id}  {run.outcome:<26}  {run.source_name}")


@app.command()
def show(run_id: str) -> None:
    """Print the stored report of a run as JSON."""
    report = Store(get_settings().db_path).get_report(run_id)
    if report is None:
        typer.echo(f"error: no run {run_id!r}", err=True)
        raise typer.Exit(1)
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


@app.command()
def mcp() -> None:  # pragma: no cover - blocks on stdio; tested through a real client
    """Serve the MCP server over stdio (for Claude Desktop and other MCP clients)."""
    from muaqqib.mcp_server import main  # noqa: PLC0415 - keep CLI start-up light

    main()


def exposure_problem(host: str, settings: Settings) -> str | None:
    """Why serving on ``host`` would be unsafe with ``settings``, or None.

    Stored runs hold whole letters, identity numbers included, so the API only
    listens beyond this machine when a bearer token protects it.
    """
    if settings.api_token is not None:
        return None
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if loopback:
        return None
    return f"set MUAQQIB_API_TOKEN before serving on {host}: stored runs hold personal data"


@app.command()
def api(
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
) -> None:  # pragma: no cover - blocks serving; the app is tested with TestClient
    """Serve the REST API with uvicorn."""
    import uvicorn  # noqa: PLC0415

    problem = exposure_problem(host, get_settings())
    if problem:
        typer.echo(f"error: {problem}", err=True)
        raise typer.Exit(2)
    uvicorn.run("muaqqib.api:app", host=host, port=port)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()
