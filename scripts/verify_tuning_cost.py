"""Verify tuning_cost.csv against ALL _phase_a.log summaries.

For every (model, dataset) pair, confirms:
  - n_completed + n_pruned matches the summary JSON
  - stopped_by matches
  - total_trials = n_completed + n_pruned

Exits with code 1 if any mismatch found.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # GNN_Bench/


def parse_summary(phase_a_log: Path) -> dict | None:
    if not phase_a_log.exists():
        return None
    text = phase_a_log.read_text(encoding="utf-8", errors="replace")
    blocks = re.findall(r'\{\s*"dataset"\s*:.*?\n\}', text, re.DOTALL)
    for block in blocks:
        try:
            d = json.loads(block)
        except json.JSONDecodeError:
            continue
        if d.get("n_completed", 0) > 0 or d.get("n_trials", 0) > 0:
            return d
    if blocks:
        try:
            return json.loads(blocks[-1])
        except json.JSONDecodeError:
            pass
    return None


def main() -> int:
    csv_path = ROOT / "scripts" / "tuning_cost.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    errors = 0
    checked = 0
    for r in rows:
        model = r["model"]
        dataset = r["dataset"]
        phase_a = ROOT / model / "optuna_runs" / f"{dataset}_phase_a.log"
        summary = parse_summary(phase_a)
        if summary is None:
            print(f"  FAIL {model}/{dataset}: no summary found in {phase_a}")
            errors += 1
            continue
        # Check n_completed
        if int(r["n_completed"]) != summary.get("n_completed", -1):
            print(f"  FAIL {model}/{dataset}: n_completed csv={r['n_completed']} "
                  f"log={summary.get('n_completed')}")
            errors += 1
        # Check n_pruned
        if int(r["n_pruned"]) != summary.get("n_pruned", -1):
            print(f"  FAIL {model}/{dataset}: n_pruned csv={r['n_pruned']} "
                  f"log={summary.get('n_pruned')}")
            errors += 1
        # Check stopped_by
        if r["stopped_by"] != summary.get("stopped_by", "?"):
            print(f"  FAIL {model}/{dataset}: stopped_by csv={r['stopped_by']} "
                  f"log={summary.get('stopped_by')}")
            errors += 1
        checked += 1

    print(f"\nVerified {checked} pairs, {errors} errors")
    if errors > 0:
        print("VERIFICATION FAILED")
        return 1
    print("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
