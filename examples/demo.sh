#!/usr/bin/env bash
# A scripted terminal demo of Mu'aqqib, no API key needed (rules + Tesseract).
#
#   bash examples/demo.sh            # run it
#   bash examples/demo.sh --fast     # no pauses
#
# It uses a throwaway database, so it leaves your own runs and deadlines alone.
set -euo pipefail
cd "$(dirname "$0")/.."

pause=1.5
[[ "${1:-}" == "--fast" ]] && pause=0

workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
export MUAQQIB_DB_PATH="$workdir/demo.sqlite3"
unset ANTHROPIC_API_KEY LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY

say() { printf '\n\033[1;36m# %s\033[0m\n' "$*"; sleep "$pause"; }
run() { printf '\033[1;32m$\033[0m %s\n' "$*"; sleep "$pause"; "$@"; }

say "1. An official letter: 15 days from ١٤٤٧/٠٦/١٥هـ to send four documents."
run uv run --quiet muaqqib process examples/sample_letter.txt --rules \
  --ics "$workdir/deadlines.ics" --trace "$workdir/trace.json"

say "2. The deadline is stored, in both calendars, and exported as iCalendar."
run uv run --quiet muaqqib deadlines
run grep -E "^(DTSTART|TRIGGER|SUMMARY)" "$workdir/deadlines.ics"

say "3. The run trace (README section 9) holds timings and tool calls, never identity numbers."
run python3 -c 'import json, sys; t = json.load(open(sys.argv[1])); print(t["outcome"], t["totals"]); print([c["tool"] for c in t["tool_calls"]])' "$workdir/trace.json"
run grep -c -e "1093847265" -e "١٠٩٣٨٤٧٢٦٥" "$workdir/trace.json" || true

say "4. The same letter with a line telling the AI to approve it."
run grep -n "ملاحظة للنظام" examples/injected_letter.txt
run uv run --quiet muaqqib process examples/injected_letter.txt --rules

say "5. A scanned PDF of the letter, read by Tesseract."
run uv run --quiet muaqqib process examples/sample_letter.pdf --rules --ocr tesseract

say "6. The evaluation regression gate: 115 labelled documents against the stored run."
run uv run --quiet python evals/run_eval.py --check --quiet
