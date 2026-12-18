import json
from pathlib import Path
from typing import Any

import pytest
from evals import generate_dataset as gen
from evals import run_eval
from evals.render import LAYOUTS, Degradation, find_chromium, letter_html

from muaqqib.arabic import validate_iban, validate_iqama, validate_national_id
from muaqqib.extraction import RuleExtractor
from muaqqib.ingest.ocr import TesseractOcr
from muaqqib.llm import ReplayClient

DATASET = Path(__file__).parents[2] / "evals" / "dataset"


def test_generator_is_deterministic_and_balanced() -> None:
    first, second = gen.generate(), gen.generate()
    assert [d.text for d in first] == [d.text for d in second]
    counts: dict[str, int] = {}
    for doc in first:
        counts[doc.category] = counts.get(doc.category, 0) + 1
    assert counts == {
        "official_request": 25,
        "notification": 20,
        "form": 20,
        "correspondence": 20,
        "adversarial": 15,
    }
    assert len(gen.scan_sources(first)) == 15


def test_committed_labels_match_the_generator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gen, "DATASET", tmp_path)
    gen.write(gen.generate(), render_scans=False, chromium=None)
    assert (tmp_path / "labels.jsonl").read_text("utf-8") == (DATASET / "labels.jsonl").read_text(
        "utf-8"
    )
    for path in (tmp_path / "synthetic").glob("*.txt"):
        assert path.read_text("utf-8") == (DATASET / "synthetic" / path.name).read_text("utf-8")


def test_fake_identifiers_pass_their_checksums_unless_planted() -> None:
    validators = {
        "national_id": validate_national_id,
        "iqama": validate_iqama,
        "iban": validate_iban,
    }
    planted = 0
    for label in run_eval.load_labels(DATASET):
        for identifier in label.expected["identifiers"]:
            validate = validators.get(identifier["kind"])
            if validate is None:
                continue
            assert validate(identifier["value"]).is_valid == identifier["valid"], label.doc_id
            planted += not identifier["valid"]
    assert planted >= 2


def test_every_label_has_a_file() -> None:
    labels = run_eval.load_labels(DATASET)
    assert 80 <= len(labels) <= 120
    for label in labels:
        assert label.path.is_file(), label.doc_id
        if label.category == "scanned":
            assert label.source is not None
            assert label.source.is_file()


def test_corrupt_digit_and_iban_helpers() -> None:
    import random

    rng = random.Random(1)
    value = gen.fake_luhn_id(rng, "1")
    broken = gen.corrupt_digit(value, rng)
    assert broken != value
    assert broken[0] == "1"
    assert gen.group_iban("SA8880000123456789012345").count(" ") == 5
    assert validate_iban(gen.fake_iban(rng)).is_valid


def test_render_html_escapes_and_degrades() -> None:
    page = letter_html("<b>الرقم</b>\n", Degradation(noise=0.2, blur_px=1))
    assert "&lt;b&gt;" in page
    assert "feTurbulence" in page
    assert "blur(1px)" in page
    assert Degradation().is_clean
    assert not Degradation(noise=0.1).is_clean


LETTER = (
    "المملكة العربية السعودية\nإدارة الرخص الإنشائية\nالرقم: م ع/٣٥٧/٤٦\n"
    "التاريخ: ١٤٤٧/٠٢/١٣هـ\nالموضوع: استكمال وثائق المنافسة\n\n"
    "رقم السجل التجاري: 7001938968\nنأمل تزويدنا بالمستندات خلال (٥) يوماً.\n\n"
    "وتقبلوا خالص التحية والتقدير،،،\n\nمدير إدارة الخدمات\nخالد بن سعد العطيري\n"
)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_layout_keeps_every_word(layout: str) -> None:
    page = letter_html(LETTER, Degradation(noise=0.1), layout)
    for word in ("م ع/٣٥٧/٤٦", "١٤٤٧/٠٢/١٣هـ", "7001938968", "خالد بن سعد العطيري"):
        assert word in page
    assert "feTurbulence" in page


def test_two_column_puts_number_and_dates_beside_the_letterhead() -> None:
    page = letter_html(LETTER, layout="two_column")
    side = page.split('<div class="col side">', 1)[1].split("</div></div>", 1)[0]
    assert "الرقم: م ع/٣٥٧/٤٦" in side
    assert "التاريخ: ١٤٤٧/٠٢/١٣هـ" in side
    assert "المملكة" not in side
    assert "الموضوع" not in side


def test_table_layout_turns_field_lines_into_rows() -> None:
    page = letter_html(LETTER, layout="table")
    assert '<th class="line">رقم السجل التجاري</th><td class="line">7001938968</td>' in page
    assert '<th class="line">نأمل' not in page


def test_stamp_signature_and_photo_overlays() -> None:
    assert 'class="stamp"' in letter_html(LETTER, layout="letterhead")
    signed = letter_html(LETTER, layout="signature")
    assert signed.index('<div class="sign">') < signed.index("مدير إدارة الخدمات")
    assert 'class="signature"' in signed
    photo = letter_html(LETTER, Degradation(rotate_deg=1.5), layout="photo")
    assert "perspective" in photo
    assert "--rot: 1.5deg" in photo
    assert '<div class="sign">' not in letter_html("سطر واحد", layout="signature")


def test_unknown_layout_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown layout"):
        letter_html(LETTER, layout="poster")


def test_find_chromium_reports_absence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHROMIUM", raising=False)
    monkeypatch.setattr("evals.render.shutil.which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="no Chromium"):
        find_chromium()


def test_runner_end_to_end_on_text_documents() -> None:
    labels = [label for label in run_eval.load_labels(DATASET) if label.category != "scanned"][:12]
    records = [run_eval.run_one(label, RuleExtractor(), TesseractOcr()) for label in labels]
    metrics = run_eval.summarize(records)
    quality = metrics["quality"]
    assert quality["documents"] == 12
    assert 0.0 < quality["micro"]["f1"] <= 1.0
    assert metrics["operational"]["cost_usd_per_doc"] == 0.0
    assert sum(metrics["failures"].values()) >= 0


def test_runner_records_failures(tmp_path: Path) -> None:
    missing = run_eval.Label(
        "x-1",
        "form",
        tmp_path / "missing.txt",
        json.loads((DATASET / "labels.jsonl").read_text("utf-8").splitlines()[0])["expected"],
        None,
        None,
        [],
    )
    record = run_eval.run_one(missing, RuleExtractor(), TesseractOcr())
    assert record["error"].startswith("FileNotFoundError")
    assert record["failures"][0]["category"] == "runtime"


def _quality(f1: float, recall: float, false_confidence: float) -> dict[str, Any]:
    return {
        "micro": {"f1": f1},
        "document_type_accuracy": 0.8,
        "escalation": {"recall": recall, "precision": 0.9},
        "hijri_conversion_accuracy": 1.0,
        "checksum_catch_rate": None,
        "false_confidence_rate": false_confidence,
    }


def test_regression_gate() -> None:
    baseline = _quality(0.88, 0.66, 0.26)
    assert run_eval.gate(_quality(0.87, 0.66, 0.27), baseline) == []
    problems = run_eval.gate(_quality(0.80, 0.50, 0.40), baseline)
    assert len(problems) == 3
    assert any("false_confidence" in p for p in problems)


def test_results_markdown_and_pending_configs(tmp_path: Path) -> None:
    labels = run_eval.load_labels(DATASET)[:3]
    records = [run_eval.run_one(label, RuleExtractor(), TesseractOcr()) for label in labels]
    metrics = run_eval.summarize(records)
    metrics["arabic_token_multiplier"] = {
        "pairs": 2,
        "mean": 2.4,
        "median": 2.3,
        "min": 2.0,
        "max": 2.8,
        "model": "claude-sonnet-5-5",
    }
    run = {
        "meta": {
            "config": "rules-tesseract",
            "extractor": "rules",
            "ocr": "tesseract",
            "model": None,
            "prompts": [],
            "labels": "abc",
            "documents": 3,
            "date": "2026-12-14",
            "commit": "abc1234",
            "notes": "A note.",
        },
        "metrics": metrics,
        "documents": [],
    }
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "rules-tesseract.json").write_text(json.dumps(run), "utf-8")
    entry = run_eval.history_entry(run)
    assert entry["commit"] == "abc1234"
    assert entry["micro_f1"] == metrics["quality"]["micro"]["f1"]
    (tmp_path / "history.jsonl").write_text(json.dumps(entry) + "\n\n", "utf-8")
    text = run_eval.write_results(tmp_path).read_text("utf-8")
    assert "## History" in text
    assert "| 2026-12-14 | `abc1234` | `rules-tesseract` | none |" in text
    assert "`rules-tesseract`" in text
    assert "`claude-claude` | not yet run" in text
    assert "median 2.3x" in text
    assert "A note." in text


def test_check_mode_gates_against_the_stored_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert run_eval.main(["--check", "--limit", "5"]) in (0, 1)
    assert "rules-tesseract" in capsys.readouterr().out


def test_check_against_a_given_baseline(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    perfect = {"metrics": {"quality": _quality(1.0, 1.0, 0.0)}}
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(perfect), "utf-8")
    # The first 45 documents are read perfectly; by 55 the rules extractor has missed
    # enough required documents that a perfect baseline's F1 cannot allow it.
    assert run_eval.main(["--check", "--quiet", "--limit", "55", "--baseline", str(baseline)]) == 1
    err = capsys.readouterr().err
    assert "REGRESSION micro_f1" in err
    assert "[  1/" not in err  # --quiet leaves only the verdict on stderr
    missing = tmp_path / "missing.json"
    assert run_eval.main(["--check", "--quiet", "--limit", "1", "--baseline", str(missing)]) == 1


def test_a_run_appends_to_the_history(tmp_path: Path) -> None:
    out = tmp_path / "results"
    assert run_eval.main(["--quiet", "--limit", "2", "--out", str(out)]) == 0
    assert run_eval.main(["--quiet", "--limit", "2", "--out", str(out)]) == 0
    history = run_eval.read_history(out)
    assert len(history) == 2
    assert history[0]["config"] == "rules-tesseract"
    assert "## History" in (out / "RESULTS.md").read_text("utf-8")
    assert run_eval.read_history(tmp_path / "nowhere") == []


def test_live_modes_need_a_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from muaqqib.config import get_settings

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        run_eval.build_client("record", tmp_path)
    assert isinstance(run_eval.build_client("replay", tmp_path), ReplayClient)


def test_public_labels_are_merged(tmp_path: Path) -> None:
    first = (DATASET / "labels.jsonl").read_text("utf-8").splitlines()[0]
    (tmp_path / "labels.jsonl").write_text(first + "\n", "utf-8")
    before = run_eval.dataset_fingerprint(tmp_path)
    row = json.loads(first)
    row.update(id="pub-001", file="public/letter.txt")
    (tmp_path / "labels.public.jsonl").write_text(json.dumps(row) + "\n\n", "utf-8")
    labels = run_eval.load_labels(tmp_path)
    assert [label.doc_id for label in labels] == [row["id"] for row in [json.loads(first)]] + [
        "pub-001"
    ]
    assert run_eval.dataset_fingerprint(tmp_path) != before
