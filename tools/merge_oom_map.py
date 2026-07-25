"""Merge the per-batch OOM-map CSVs into tools/oom_map.csv and print a
per-(model, dataset) feasibility summary.

The homogeneous-view batch (oom_map_homo.csv) contains stale shgn rows from a
run where shgn's required ``beta`` hparam was missing (status='error'); the
authoritative shgn rows live in oom_map_shgn.csv, so the homo shgn rows are
dropped here.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SOURCES = [
    ("oom_map_homo.csv", lambda r: r["model"] != "shgn"),
    ("oom_map_shgn.csv", lambda r: True),
    ("oom_map_han.csv", lambda r: True),
]
FIELDS = ["model", "dataset", "num_layers", "hidden_dim", "heads",
          "edge_emb_dim", "num_bases", "status", "per_epoch_s", "peak_gb",
          "trial_est_min", "num_params"]
MODELS = ["hgcn", "rgcn", "hgat", "shgn", "han"]
DATASETS = ["dblp", "acm", "imdb", "freebase"]


def main() -> None:
    rows: list[dict[str, str]] = []
    for fn, keep in SOURCES:
        path = TOOLS / fn
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows.extend(r for r in csv.DictReader(f) if keep(r))

    rows.sort(key=lambda r: (MODELS.index(r["model"]),
                             DATASETS.index(r["dataset"])))
    with open(TOOLS / "oom_map.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"merged rows: {len(rows)} -> tools/oom_map.csv\n")
    for m in MODELS:
        for d in DATASETS:
            sub = [r for r in rows if r["model"] == m and r["dataset"] == d]
            if not sub:
                continue
            n_ok = sum(1 for r in sub if r["status"] == "ok")
            other = Counter(r["status"] for r in sub if r["status"] != "ok")
            tag = "  " + " ".join(f"{v}{k}" for k, v in other.items()) if other else ""
            print(f"{m:5s} {d:9s} {n_ok:3d}/{len(sub):3d} feasible{tag}")


if __name__ == "__main__":
    main()
