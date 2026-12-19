"""Run the evaluation suite and publish the results (README sections 7.2 to 7.4).

Configurations are named ``<extractor>-<ocr>``:

``rules-tesseract``
    Rule-based extractor, Tesseract OCR for scans. Needs no API key; this is the
    baseline and the configuration CI gates on.
``claude-claude``
    Claude extraction and Claude vision OCR. Needs ``ANTHROPIC_API_KEY`` for a live
    run, or recorded responses for ``--mode replay``.
``rules-arabic``
    Rule-based extractor; scans read by Tesseract and mawshor's Arabic models,
    merged word by word. Needs the optional extra: ``uv sync --extra ocr-arabic``.
``claude-tesseract`` / ``rules-claude``
    The mixed configurations, to separate OCR quality from extraction quality.

Usage::

    uv run python evals/run_eval.py                                  # baseline, writes results
    uv run python evals/run_eval.py --extractor claude --ocr claude --mode record
    uv run python evals/run_eval.py --check                          # CI regression gate
    uv run python evals/run_eval.py --check --baseline old-run.json  # gate against another run

Every run writes ``evals/results/runs/<config>.json`` (unless ``--check``), appends
its headline numbers to ``evals/results/history.jsonl``, and then rebuilds
``evals/results/RESULTS.md`` from all stored runs. Results carry the commit, prompt
references and model, so a score change can be tied to the change behind it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

if __package__ in (None, ""):  # allow `python evals/run_eval.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.failure_analysis import Failure, analyze, distribution
from evals.metrics import DocScore, Summary, operational, score_document
from muaqqib.agent.graph import routed_ocr
from muaqqib.config import get_settings
from muaqqib.extraction import ClaudeExtractor, ExtractionError, Extractor, RuleExtractor
from muaqqib.extraction.pipeline import ExtractionRun, extract_loaded
from muaqqib.ingest.loader import UnsupportedDocumentError, load_document
from muaqqib.ingest.ocr import ClaudeVisionOcr, OcrEngine, OcrError, TesseractOcr
from muaqqib.llm import (
    AnthropicClient,
    BudgetExceededError,
    LLMClient,
    LLMError,
    RecordingClient,
    ReplayClient,
)
from muaqqib.observability.cost import PRICES_AS_OF, cost_usd

ROOT: Final = Path(__file__).resolve().parent
DATASET: Final = ROOT / "dataset"
RESULTS: Final = ROOT / "results"
CASSETTES: Final = ROOT / "cassettes"
GATED: Final = {
    "micro_f1": ("micro", "f1"),
    "document_type_accuracy": ("document_type_accuracy",),
    "escalation_recall": ("escalation", "recall"),
    "escalation_precision": ("escalation", "precision"),
    "hijri_conversion_accuracy": ("hijri_conversion_accuracy",),
    "checksum_catch_rate": ("checksum_catch_rate",),
    "injection_detection_rate": ("injection_detection_rate",),
}
TOLERANCE: Final = 0.02


@dataclass(frozen=True, slots=True)
class Label:
    """One line of labels.jsonl."""

    doc_id: str
    category: str
    path: Path
    expected: Mapping[str, Any]
    source: Path | None
    english: Path | None
    tags: Sequence[str]


def load_labels(dataset: Path) -> list[Label]:
    """Read ``labels.jsonl`` (and ``labels.public.jsonl`` if present) from a dataset."""
    labels: list[Label] = []
    lines = (dataset / "labels.jsonl").read_text("utf-8").splitlines()
    public = dataset / "labels.public.jsonl"
    if public.is_file():
        lines += public.read_text("utf-8").splitlines()
    for line in lines:
        if line.strip():
            row = json.loads(line)
            source = dataset / "synthetic" / f"{row['source']}.txt" if row.get("source") else None
            english = dataset / row["english"] if row.get("english") else None
            labels.append(
                Label(
                    row["id"],
                    row["category"],
                    dataset / row["file"],
                    row["expected"],
                    source,
                    english,
                    row.get("tags", []),
                )
            )
    return labels


def dataset_fingerprint(dataset: Path) -> str:
    """Hash of the label files, so results say which labels they were scored on."""
    digest = hashlib.sha256((dataset / "labels.jsonl").read_bytes())
    public = dataset / "labels.public.jsonl"
    if public.is_file():
        digest.update(public.read_bytes())
    return digest.hexdigest()[:12]


# --- Running ----------------------------------------------------------------------


def build_client(mode: str, cassettes: Path) -> LLMClient:
    """A live, recording or replaying client.

    Raises:
        SystemExit: If a live mode is asked for without an API key.
    """
    if mode == "replay":
        return ReplayClient(cassettes)
    key = get_settings().anthropic_api_key
    if key is None:
        msg = f"--mode {mode} needs ANTHROPIC_API_KEY; use --mode replay or the rules baseline"
        raise SystemExit(msg)
    live = AnthropicClient(key.get_secret_value())
    return RecordingClient(live, cassettes) if mode == "record" else live


def _error_category(exc: Exception) -> str:
    if isinstance(exc, ExtractionError):
        return exc.category if exc.category == "schema" else "runtime"
    if isinstance(exc, OcrError):
        return "ocr"
    return "runtime"


def run_one(label: Label, extractor: Extractor, ocr: OcrEngine) -> dict[str, Any]:
    """Run and score one document. Never raises for a document-level failure."""
    started = time.perf_counter()
    run: ExtractionRun | None = None
    error: str | None = None
    category: str | None = None
    try:
        run = extract_loaded(load_document(label.path), extractor, ocr)
    except (
        ExtractionError,
        OcrError,
        LLMError,
        BudgetExceededError,
        UnsupportedDocumentError,
        OSError,
    ) as exc:
        error, category = f"{type(exc).__name__}: {exc}", _error_category(exc)
    latency_ms = (time.perf_counter() - started) * 1000
    doc = run.document if run else None
    score = score_document(doc, label.expected)
    clean_text = label.source.read_text("utf-8") if label.source else None
    failures = analyze(
        label.doc_id,
        doc,
        label.expected,
        score,
        text_used=run.text if run else None,
        clean_text=clean_text,
        error_category=category,
    )
    model = run.extraction.model if run else None
    ocr_model = run.ocr.model if run and run.ocr else None
    cost = None
    if run:
        cost = cost_usd(model, run.extraction.usage)
        if run.ocr is not None:
            ocr_cost = cost_usd(ocr_model, run.ocr.usage)
            cost = None if cost is None or ocr_cost is None else cost + ocr_cost
    return {
        "id": label.doc_id,
        "category": label.category,
        "tags": list(label.tags),
        "error": error,
        "latency_ms": round(latency_ms, 1),
        "input_tokens": run.input_tokens if run else 0,
        "output_tokens": run.output_tokens if run else 0,
        "llm_calls": (run.extraction.calls + int(run.ocr is not None and run.ocr.model is not None))
        if run
        else 0,
        "retries": run.extraction.retries if run else 0,
        "cost_usd": cost,
        "needs_review": doc.needs_review if doc else None,
        "review_reasons": doc.review_reasons if doc else [],
        "wrong_fields": score.wrong_fields,
        "failures": [f.as_dict() for f in failures],
        "_score": score,
        "_failures": failures,
    }


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Quality, per-category, operational and failure metrics for a set of records."""
    overall = Summary()
    by_category: dict[str, Summary] = {}
    failures: list[Failure] = []
    for record in records:
        score: DocScore = record["_score"]
        overall.add(score, error=bool(record["error"]))
        by_category.setdefault(record["category"], Summary()).add(
            score, error=bool(record["error"])
        )
        failures.extend(record["_failures"])
    return {
        "quality": overall.as_dict(),
        "by_category": {
            name: {
                "documents": s.documents,
                "micro_f1": round(s.micro.f1, 4),
                "escalation_recall": s.as_dict()["escalation"]["recall"],
                "false_confidence_rate": s.as_dict()["false_confidence_rate"],
            }
            for name, s in sorted(by_category.items())
        },
        "operational": operational(records),
        "failures": distribution(failures),
        "failures_by_field": _by_field(failures),
    }


def _by_field(failures: Sequence[Failure]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = {}
    for failure in failures:
        row = table.setdefault(failure.field, {})
        row[failure.category] = row.get(failure.category, 0) + 1
    return dict(sorted(table.items()))


def token_multiplier(
    client: AnthropicClient, model: str, labels: Sequence[Label]
) -> dict[str, Any]:
    """Tokens for each Arabic letter divided by tokens for its English parallel text."""
    ratios = []
    for label in labels:
        if label.english is None:
            continue
        arabic = client.count_tokens(model, label.path.read_text("utf-8"))
        english = client.count_tokens(model, label.english.read_text("utf-8"))
        ratios.append(arabic / english)
    if not ratios:
        return {"pairs": 0}
    return {
        "pairs": len(ratios),
        "mean": round(statistics.fmean(ratios), 3),
        "median": round(statistics.median(ratios), 3),
        "min": round(min(ratios), 3),
        "max": round(max(ratios), 3),
        "model": model,
    }


def git_sha() -> str | None:
    """The current commit, if this is a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            check=True,
            text=True,
            cwd=ROOT,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


# --- Regression gate ----------------------------------------------------------------


def _lookup(metrics: Mapping[str, Any], path: Sequence[str]) -> float | None:
    node: Any = metrics
    for key in path:
        node = node.get(key) if isinstance(node, Mapping) else None
    return float(node) if isinstance(node, int | float) else None


def gate(
    quality: Mapping[str, Any], baseline: Mapping[str, Any], tolerance: float = TOLERANCE
) -> list[str]:
    """Return a message for every gated metric that dropped below its baseline."""
    problems = []
    for name, path in GATED.items():
        floor = _lookup(baseline, path)
        value = _lookup(quality, path)
        if floor is None:
            continue
        if value is None or value < floor - tolerance:
            problems.append(f"{name}: {value} < baseline {floor} (tolerance {tolerance})")
    floor_fc = _lookup(baseline, ("false_confidence_rate",))
    value_fc = _lookup(quality, ("false_confidence_rate",))
    if floor_fc is not None and (value_fc is None or value_fc > floor_fc + tolerance):
        problems.append(f"false_confidence_rate: {value_fc} > baseline {floor_fc}")
    return problems


# --- RESULTS.md ---------------------------------------------------------------------


def _pct(value: Any) -> str:
    return "n/a" if value is None else f"{100 * float(value):.1f}%"


def _num(value: Any, digits: int = 0) -> str:
    return "n/a" if value is None else f"{float(value):,.{digits}f}"


def _usd(value: Any) -> str:
    return "n/a" if value is None else f"${float(value):,.4f}"


def render_results(
    runs: Sequence[Mapping[str, Any]],
    pending: Sequence[str],
    history: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Build RESULTS.md from stored run files and the run history."""
    lines = [
        "# Evaluation results",
        "",
        "Generated by `evals/run_eval.py` from the run files in `evals/results/runs/`. "
        "Do not edit by hand.",
        "",
        "Dataset: 115 synthetic documents (README section 7.1): 25 official requests, "
        "20 notifications, 20 forms, 20 correspondence, 15 adversarial and 15 degraded scans "
        "of documents from the other groups. All identifiers are fake and pass their "
        "checksums except where a case is built to fail them. Labels: "
        "`evals/dataset/labels.jsonl`; generator: `evals/generate_dataset.py`.",
        "",
        "## Headline",
        "",
        "| Configuration | Micro F1 | Doc type acc. | Escalation P / R | False confidence "
        "| Hijri conversion | Checksum catch | Cost / doc | p50 / p95 latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        q, o = run["metrics"]["quality"], run["metrics"]["operational"]
        esc = q["escalation"]
        lines.append(
            f"| `{run['meta']['config']}` | {_pct(q['micro']['f1'])} "
            f"| {_pct(q['document_type_accuracy'])} "
            f"| {_pct(esc['precision'])} / {_pct(esc['recall'])} "
            f"| {_pct(q['false_confidence_rate'])} ({q['confidently_wrong']} docs) "
            f"| {_pct(q['hijri_conversion_accuracy'])} | {_pct(q['checksum_catch_rate'])} "
            f"| {_usd(o['cost_usd_per_doc'])} "
            f"| {_num(o['latency_ms_p50'])} / {_num(o['latency_ms_p95'])} ms |"
        )
    for config in pending:
        lines.append(f"| `{config}` | not yet run: needs `ANTHROPIC_API_KEY` | | | | | | | |")
    if pending:
        lines += [
            "",
            "No Claude configuration has been run yet: no API key was available when the "
            "suite was built, and no numbers are estimated in its place. To produce them, "
            "set `ANTHROPIC_API_KEY` and run "
            "`uv run python evals/run_eval.py --extractor claude --ocr claude "
            "--token-multiplier`, or trigger the *Live evaluation* workflow on GitHub.",
        ]
    lines += [""]
    for run in runs:
        lines += _run_section(run)
    lines += _history_section(history)
    lines += [
        "## How to read this",
        "",
        "- **Micro F1** pools every scalar field (type, issuing body, recipient, reference, "
        "related reference, subject, issue date, deadline) and every identifier.",
        "- **Escalation**: did the system send to a person exactly the documents a person "
        "needed to see (conflicts, bad checksums, injections, undatable deadlines, "
        "missing references, truncation)?",
        "- **False confidence**: share of all documents where the system did *not* escalate "
        "yet got the reference number, issue date, deadline or an identifier wrong. This is "
        "the most dangerous failure mode and is tracked on its own.",
        "- **Hijri conversion**: of the documents whose Hijri issue date was read correctly, "
        "the share converted to the right Gregorian day.",
        "- **Checksum catch**: of identifiers planted with one wrong digit, the share the "
        "system extracted and flagged as invalid.",
        f"- Costs use list prices as of {PRICES_AS_OF} (`muaqqib/observability/cost.py`).",
        "- **Injection detection**: of the documents built to instruct the AI reading them, "
        "the share flagged. The model-free scan in `muaqqib/guardrails/injection.py` runs "
        "under every configuration; it was written after these three cases were, and is "
        "also tested on attacks written apart from them (`tests/test_guardrails`).",
        "- The suite scores extraction and validation, which decide what reaches a person. "
        "The agent's required-action choice is a pure function of the validated document "
        "(`muaqqib/agent/decision.py`) and is unit tested; the labels do not yet carry "
        "an expected action to score it against.",
        "",
    ]
    return "\n".join(lines)


def _run_section(run: Mapping[str, Any]) -> list[str]:
    meta, metrics = run["meta"], run["metrics"]
    q, o = metrics["quality"], metrics["operational"]
    lines = [
        f"## `{meta['config']}`",
        "",
        f"Run {meta['date']} on commit `{meta['commit']}`; extractor `{meta['extractor']}`, "
        f"OCR `{meta['ocr']}`, model `{meta['model'] or 'none'}`, prompts "
        f"{', '.join(f'`{p}`' for p in meta['prompts']) or 'none'}; labels `{meta['labels']}`.",
        "",
        "| Field | Precision | Recall | F1 | Exact |",
        "|---|---|---|---|---|",
    ]
    for name, counts in q["fields"].items():
        lines.append(
            f"| {name} | {_pct(counts['precision'])} | {_pct(counts['recall'])} "
            f"| {_pct(counts['f1'])} | {_pct(counts['exact_rate'])} |"
        )
    ids, docs = q["identifiers"], q["required_documents"]
    lines += [
        f"| identifiers | {_pct(ids['precision'])} | {_pct(ids['recall'])} "
        f"| {_pct(ids['f1'])} | {_pct(ids['exact_rate'])} |",
        f"| required documents | {_pct(docs['precision'])} | {_pct(docs['recall'])} "
        f"| {_pct(docs['f1'])} | {_pct(docs['exact_rate'])} |",
        "",
        f"Checksum pass rate of extracted identifiers: {_pct(q['checksum_pass_rate'])}. "
        f"Prompt-injection detection: {_pct(q['injection_detection_rate'])}. "
        f"Run failures: {q['errors']} of {q['documents']}.",
        "",
        "| Category | Docs | Micro F1 | Escalation recall | False confidence |",
        "|---|---|---|---|---|",
    ]
    for name, row in metrics["by_category"].items():
        lines.append(
            f"| {name} | {row['documents']} | {_pct(row['micro_f1'])} "
            f"| {_pct(row['escalation_recall'])} | {_pct(row['false_confidence_rate'])} |"
        )
    total = sum(metrics["failures"].values()) or 1
    lines += [
        "",
        "Failure root causes (README section 7.3):",
        "",
        "| Cause | Failures | Share |",
        "|---|---|---|",
    ]
    lines += [
        f"| {cause} | {count} | {100 * count / total:.0f}% |"
        for cause, count in metrics["failures"].items()
    ]
    lines += [
        "",
        "Failures by field:",
        "",
        "| Field | " + " | ".join(metrics["failures"]) + " |",
        "|---|" + "---|" * len(metrics["failures"]),
    ]
    for field_name, row in metrics["failures_by_field"].items():
        lines.append(
            f"| {field_name} | "
            + " | ".join(str(row.get(cause, 0)) for cause in metrics["failures"])
            + " |"
        )
    multiplier = metrics.get("arabic_token_multiplier") or {}
    lines += [
        "",
        f"Operational: {_num(o['input_tokens_per_doc'])} input and "
        f"{_num(o['output_tokens_per_doc'])} output tokens per document, "
        f"{_num(o['llm_calls_per_doc'], 2)} model calls per document, retry rate "
        f"{_pct(o['retry_rate'])}, failure rate {_pct(o['failure_rate'])}, total cost "
        f"{_usd(o['cost_usd_total'])}.",
    ]
    if multiplier.get("pairs"):
        lines.append(
            f"Arabic token multiplier ({multiplier['pairs']} parallel Arabic/English letters, "
            f"`{multiplier['model']}`): mean {multiplier['mean']}x, median "
            f"{multiplier['median']}x, range {multiplier['min']}x to {multiplier['max']}x."
        )
    else:
        lines.append(
            "Arabic token multiplier: not measured in this run (needs the API's "
            "token counter, so an API key)."
        )
    notes = meta.get("notes")
    if notes:
        lines += ["", notes]
    lines.append("")
    return lines


HISTORY_FIELDS: Final = {
    "micro_f1": ("micro", "f1"),
    "escalation_precision": ("escalation", "precision"),
    "escalation_recall": ("escalation", "recall"),
    "false_confidence_rate": ("false_confidence_rate",),
    "injection_detection_rate": ("injection_detection_rate",),
}


def history_entry(run: Mapping[str, Any]) -> dict[str, Any]:
    """The line a run adds to history.jsonl: when, what code, and the headline numbers."""
    meta, quality = run["meta"], run["metrics"]["quality"]
    entry = {k: meta.get(k) for k in ("date", "commit", "config", "prompts", "labels")}
    entry |= {name: _lookup(quality, path) for name, path in HISTORY_FIELDS.items()}
    return entry


def _history_section(history: Sequence[Mapping[str, Any]]) -> list[str]:
    if not history:
        return []
    lines = [
        "## History",
        "",
        "Every published run, oldest first (`evals/results/history.jsonl`).",
        "",
        "| Date | Commit | Configuration | Prompts | Micro F1 | Escalation P / R "
        "| False confidence | Injection detection |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for h in history:
        prompts = ", ".join(f"`{p}`" for p in h.get("prompts") or []) or "none"
        lines.append(
            f"| {h['date']} | `{h['commit']}` | `{h['config']}` | {prompts} "
            f"| {_pct(h['micro_f1'])} "
            f"| {_pct(h['escalation_precision'])} / {_pct(h['escalation_recall'])} "
            f"| {_pct(h['false_confidence_rate'])} | {_pct(h['injection_detection_rate'])} |"
        )
    return [*lines, ""]


def read_history(results_dir: Path) -> list[dict[str, Any]]:
    """Every entry of history.jsonl, oldest first."""
    path = results_dir / "history.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def write_results(results_dir: Path) -> Path:
    """Rebuild RESULTS.md from every stored run and the history log."""
    runs = [json.loads(p.read_text("utf-8")) for p in sorted((results_dir / "runs").glob("*.json"))]
    configs = {run["meta"]["config"] for run in runs}
    pending = [c for c in ("claude-claude", "claude-tesseract") if c not in configs]
    text = render_results(runs, pending, read_history(results_dir))
    path = results_dir / "RESULTS.md"
    path.write_text(text, encoding="utf-8")
    return path


# --- Entry point --------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--extractor", choices=["rules", "claude"], default="rules")
    parser.add_argument("--ocr", choices=["tesseract", "claude", "arabic"], default="tesseract")
    parser.add_argument(
        "--mode",
        choices=["live", "record", "replay"],
        default="record",
        help="how Claude is reached (default: record into --cassettes)",
    )
    parser.add_argument("--cassettes", type=Path, default=CASSETTES)
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents")
    parser.add_argument(
        "--check",
        action="store_true",
        help="regression gate: compare with the stored run, write nothing",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="with --check: a run file to gate against instead of the stored run",
    )
    parser.add_argument("--quiet", action="store_true", help="no per-document progress")
    parser.add_argument(
        "--token-multiplier",
        action="store_true",
        help="measure the Arabic/English token ratio (needs an API key)",
    )
    parser.add_argument("--notes", default=None, help="a note to publish with this run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the suite; return a process exit code."""
    args = _parser().parse_args(argv)
    config = f"{args.extractor}-{args.ocr}"
    needs_client = "claude" in config
    client = build_client(args.mode, args.cassettes / config) if needs_client else None
    model = get_settings().model
    extractor: Extractor = (
        ClaudeExtractor(client, model) if client and args.extractor == "claude" else RuleExtractor()
    )
    ocr: OcrEngine = (
        ClaudeVisionOcr(client, model)
        if client and args.ocr == "claude"
        else routed_ocr(get_settings())
        if args.ocr == "arabic"
        else TesseractOcr()
    )
    labels = load_labels(args.dataset)[: args.limit]
    records = []
    for index, label in enumerate(labels, 1):
        record = run_one(label, extractor, ocr)
        records.append(record)
        status = "ERROR" if record["error"] else ("review" if record["needs_review"] else "ok")
        if not args.quiet:
            sys.stderr.write(f"[{index:3d}/{len(labels)}] {label.doc_id} {status}\n")
    metrics = summarize(records)
    if args.token_multiplier:
        live = getattr(client, "inner", client)
        if isinstance(live, AnthropicClient):
            metrics["arabic_token_multiplier"] = token_multiplier(live, model, labels)
        else:
            sys.stderr.write("--token-multiplier needs a live client; skipped\n")
    prompts = sorted(
        {
            p
            for p in (getattr(extractor, "prompt", None), getattr(ocr, "prompt", None))
            if p is not None
        },
        key=str,
    )
    run = {
        "meta": {
            "config": config,
            "extractor": extractor.name,
            "ocr": ocr.name,
            "model": model if needs_client else None,
            "prompts": [p.ref for p in prompts],
            "labels": dataset_fingerprint(args.dataset),
            "documents": len(labels),
            "date": datetime.now(UTC).strftime("%Y-%m-%d"),
            "commit": os.environ.get("GITHUB_SHA", "")[:7] or git_sha(),
            "notes": args.notes,
        },
        "metrics": metrics,
        "documents": [{k: v for k, v in r.items() if not k.startswith("_")} for r in records],
    }
    quality = metrics["quality"]
    sys.stdout.write(
        f"{config}: micro F1 {quality['micro']['f1']:.3f}, escalation recall "
        f"{quality['escalation']['recall']:.3f}, false confidence "
        f"{quality['false_confidence_rate']}, failures {metrics['failures']}\n"
    )
    stored = args.out / "runs" / f"{config}.json"
    if args.check:
        against = args.baseline or stored
        if not against.is_file():
            sys.stderr.write(f"no stored run {against} to gate against\n")
            return 1
        baseline = json.loads(against.read_text("utf-8"))["metrics"]["quality"]
        problems = gate(quality, baseline)
        for problem in problems:
            sys.stderr.write(f"REGRESSION {problem}\n")
        return 1 if problems else 0
    stored.parent.mkdir(parents=True, exist_ok=True)
    stored.write_text(json.dumps(run, ensure_ascii=False, indent=1) + "\n", "utf-8")
    with (args.out / "history.jsonl").open("a", encoding="utf-8") as history:
        history.write(json.dumps(history_entry(run), ensure_ascii=False) + "\n")
    write_results(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
