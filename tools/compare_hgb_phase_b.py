"""Compare Phase-B heterogeneous results vs Simple-HGN paper baselines."""
from __future__ import annotations

import csv
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PAPER = {
    "acm": {"micro": 93.61, "macro": 93.65},
    "dblp": {"micro": 96.03, "macro": 95.83},
    "imdb": {"micro": 67.86, "macro": 59.83},
}
MODELS = ["hgcn", "hgat", "rgcn", "shgn"]


def main() -> None:
    rows: dict[str, dict[str, dict]] = {}
    for m in MODELS:
        p = BASE / m / "optuna_runs" / "phase_b" / "summary.csv"
        for r in csv.DictReader(open(p, encoding="utf-8")):
            rows.setdefault(r["dataset"], {})[m] = r

    print("=== Phase-B vs Simple-HGN paper (micro / macro %) ===\n")
    hdr = (
        f"{'Dataset':<6} {'Paper':>12} {'HGCN':>12} {'HGAT':>12} "
        f"{'RGCN':>12} {'SHGN':>12} {'dMi':>7} {'dMa':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    for d in ("dblp", "acm", "imdb"):
        p = PAPER[d]

        def fmt(model: str) -> str:
            r = rows[d][model]
            mi = float(r["test_micro_mean"]) * 100
            ma = float(r["test_macro_mean"]) * 100
            return f"{mi:.2f}/{ma:.2f}"

        sh = rows[d]["shgn"]
        smi = float(sh["test_micro_mean"]) * 100
        sma = float(sh["test_macro_mean"]) * 100
        print(
            f"{d:<6} {p['micro']:.2f}/{p['macro']:.2f} "
            f"{fmt('hgcn'):>12} {fmt('hgat'):>12} {fmt('rgcn'):>12} "
            f"{fmt('shgn'):>12} {smi - p['micro']:+6.2f} {sma - p['macro']:+6.2f}"
        )
        print(
            f"       SHGN winner: rank={sh['rank']} "
            f"L={sh['hp_num_layers']} h={sh['hp_hidden_dim']} "
            f"heads={sh['hp_heads']} eb={sh['hp_edge_emb_dim']} "
            f"do={sh['hp_dropout']} lr={sh['hp_lr']} wd={sh['hp_weight_decay']}"
        )
        print()


if __name__ == "__main__":
    main()