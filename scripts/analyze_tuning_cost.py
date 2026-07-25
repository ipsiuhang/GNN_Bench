"""Compute trials-to-plateau and per-trial compute time per (model, dataset).

Reads:
  - <model>/optuna_runs/<dataset>_phase_a.log  (stdout summary JSON)
  - <model>/optuna_runs/<dataset>.log          (JournalStorage timestamps)

Outputs:
  - tuning_cost.csv  (one row per model, dataset)
  - tuning_cost.tex  (LaTeX table for Chapter 4)

Time handling:
  Resume gaps create outlier trial durations (a WAITING trial that spans a
  stop/resume shows hours-long duration). We report median and P90, which
  are robust to these outliers. Total active time excludes any trial whose
  duration exceeds 10x the median (resume artifacts).
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # GNN_Bench/

MODELS = ["gat", "gcn", "sage", "hgat", "hgcn", "rgcn", "shgn"]


def parse_summary(phase_a_log: Path) -> dict | None:
    """Extract the first non-skip summary JSON from _phase_a.log.

    Resume runs print n_trials=0; we want the original run where n_trials>0
    OR the first block that reports n_completed>0.
    """
    if not phase_a_log.exists():
        return None
    text = phase_a_log.read_text(encoding="utf-8", errors="replace")
    # Find all JSON blocks (between { and } that contain "dataset")
    # The summary JSON is multi-line, starts with {\n  "dataset":
    blocks = re.findall(r'\{\s*"dataset"\s*:.*?\n\}', text, re.DOTALL)
    for block in blocks:
        try:
            d = json.loads(block)
        except json.JSONDecodeError:
            continue
        # Skip resume-skip blocks (n_trials=0, already completed)
        if d.get("n_trials", 0) == 0 and d.get("n_completed", 0) > 0:
            # This is a resume skip — but it still has the real counts
            # from the persisted study. Use it if it's all we have.
            return d
        if d.get("n_completed", 0) > 0 or d.get("n_trials", 0) > 0:
            return d
    # Fallback: return the last block found
    if blocks:
        try:
            return json.loads(blocks[-1])
        except json.JSONDecodeError:
            pass
    return None


def parse_trial_times(journal_log: Path) -> list[dict]:
    """Extract per-trial (start, end, state) from JournalStorage .log.

    Returns list of {trial_id, start: datetime, end: datetime, state: int}.
    state: 1=COMPLETE, 2=PRUNED, 3=FAIL.
    """
    if not journal_log.exists():
        return []
    trials: dict[int, dict] = {}
    with open(journal_log, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("op_code") != 6:
                continue
            tid = rec.get("trial_id")
            if tid is None:
                continue
            t = trials.setdefault(tid, {"trial_id": tid})
            if rec.get("datetime_start"):
                t["start"] = datetime.fromisoformat(rec["datetime_start"])
            if rec.get("datetime_complete"):
                t["end"] = datetime.fromisoformat(rec["datetime_complete"])
                t["state"] = rec.get("state")
    # Only keep trials with both start and end
    return [t for t in trials.values() if "start" in t and "end" in t and "state" in t]


def compute_time_stats(trials: list[dict]) -> dict:
    """Compute median, P90, total active time (excluding outliers)."""
    # Only COMPLETE (1) and PRUNED (2) trials have meaningful durations
    durations = []
    for t in trials:
        if t.get("state") in (1, 2):
            dur = (t["end"] - t["start"]).total_seconds()
            if dur > 0:
                durations.append(dur)
    if not durations:
        return {"median_s": 0, "p90_s": 0, "total_active_min": 0, "n_timed": 0}
    durations.sort()
    n = len(durations)
    median = durations[n // 2] if n % 2 == 1 else (durations[n // 2 - 1] + durations[n // 2]) / 2
    p90_idx = min(int(n * 0.9), n - 1)
    p90 = durations[p90_idx]
    # Exclude outliers > 10x median (resume gaps)
    threshold = median * 10 if median > 0 else float("inf")
    active = [d for d in durations if d <= threshold]
    total_active = sum(active)
    return {
        "median_s": median,
        "p90_s": p90,
        "total_active_min": total_active / 60,
        "n_timed": n,
    }


def main() -> None:
    rows = []
    for model in MODELS:
        runs_dir = ROOT / model / "optuna_runs"
        if not runs_dir.exists():
            continue
        # Find all datasets from _phase_a.log files
        phase_a_files = sorted(runs_dir.glob("*_phase_a.log"))
        for phase_a_file in phase_a_files:
            dataset = phase_a_file.name.replace("_phase_a.log", "")
            summary = parse_summary(phase_a_file)
            journal_log = runs_dir / f"{dataset}.log"
            trials = parse_trial_times(journal_log)
            time_stats = compute_time_stats(trials)
            if summary is None:
                continue
            row = {
                "model": model,
                "dataset": dataset,
                "n_completed": summary.get("n_completed", 0),
                "n_pruned": summary.get("n_pruned", 0),
                "n_failed": summary.get("n_failed", 0),
                "n_collisions": summary.get("n_collisions", 0),
                "stopped_by": summary.get("stopped_by", "?"),
                "total_trials": summary.get("n_completed", 0) + summary.get("n_pruned", 0),
                "median_trial_s": round(time_stats["median_s"], 1),
                "p90_trial_s": round(time_stats["p90_s"], 1),
                "total_active_min": round(time_stats["total_active_min"], 1),
                "n_timed": time_stats["n_timed"],
            }
            rows.append(row)

    # Write CSV
    out_csv = ROOT / "scripts" / "tuning_cost.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    print(f"Wrote {out_csv} ({len(rows)} rows)")

    # Verification: print summary
    print("\n=== Verification ===")
    for r in rows:
        print(f"  {r['model']:6s} {r['dataset']:20s} "
              f"trials={r['total_trials']:3d} "
              f"(comp={r['n_completed']}, prun={r['n_pruned']}) "
              f"stopped={r['stopped_by']:8s} "
              f"median={r['median_trial_s']:7.1f}s "
              f"p90={r['p90_trial_s']:7.1f}s "
              f"total={r['total_active_min']:6.1f}min")


if __name__ == "__main__":
    main()
