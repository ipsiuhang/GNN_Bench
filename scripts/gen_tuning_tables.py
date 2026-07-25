"""Regenerate tuning cost tables with exploration and pruning metrics.

Columns per (model, dataset):
  - Completed: n_completed trials
  - Pruned: n_pruned trials
  - Explored%: (n_completed + n_pruned) / grid_size * 100
  - Prune ratio: n_pruned / (n_completed + n_pruned) * 100
  - Total time: total_active_min (formatted)

Grid sizes:
  Homo: GCN=960, GAT=3840, SAGE=1920
  Hetero: HGAT=864, HGCN=432, RGCN=1296, SHGN=1728
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # GNN_Bench/
TABLES = ROOT.parent / "dissertation" / "latex" / "tables"

GRID_HOMO = {"gcn": 960, "gat": 3840, "sage": 1920}
GRID_HETERO = {"hgat": 864, "hgcn": 432, "rgcn": 1296, "shgn": 1728}

MODEL_LABELS_HOMO = {"gcn": "GCN", "gat": "GAT", "sage": "SAGE"}
MODEL_LABELS_HETERO = {"hgat": "HGAT", "hgcn": "HGCN", "rgcn": "RGCN", "shgn": "SHGN"}


def fmt_time(minutes: float) -> str:
    if minutes < 60:
        return f"{minutes:.0f}min"
    hours = minutes / 60
    if hours < 10:
        return f"{hours:.1f}h"
    return f"{hours:.0f}h"


def build_table(df: pd.DataFrame, grids: dict, labels: dict, caption: str, label: str) -> str:
    models = list(labels.keys())
    n_models = len(models)

    # Header
    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\tiny")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append(r"\setlength{\tabcolsep}{2pt}")
    lines.append(r"\renewcommand{\arraystretch}{0.8}")

    n_cols = 1 + n_models * 4  # dataset + 4 cols per model
    col_spec = "l" + ">{\\centering\\arraybackslash}X" * (n_models * 4)
    lines.append(f"\\begin{{tabularx}}{{\\linewidth}}{{{col_spec}}}")
    lines.append(r"\toprule")

    # Model group header
    group = " & ".join(f"\\multicolumn{{4}}{{c}}{{{labels[m]}}}" for m in models)
    lines.append(f" & {group} \\\\")
    cmid = "".join(f"\\cmidrule(lr){{{i*4+2}-{i*4+5}}}" for i in range(n_models))
    lines.append(cmid)

    # Column header
    cols = " & ".join(["Comp.", "Prun.", "Expl.\\%", "Time"] * n_models)
    lines.append(f"Dataset & {cols} \\\\")
    lines.append(r"\midrule")

    # Get all datasets sorted
    datasets = sorted(df["dataset"].unique())

    for ds in datasets:
        row_parts = [ds.replace("_", "\\_")]
        for m in models:
            sub = df[(df["model"] == m) & (df["dataset"] == ds)]
            if sub.empty:
                row_parts.extend(["--", "--", "--", "--"])
                continue
            r = sub.iloc[0]
            comp = int(r["n_completed"])
            prun = int(r["n_pruned"])
            total = comp + prun
            grid = grids[m]
            explored = total / grid * 100
            prune_ratio = prun / total * 100 if total > 0 else 0
            time_str = fmt_time(r["total_active_min"])
            row_parts.append(str(comp))
            row_parts.append(str(prun))
            row_parts.append(f"{explored:.0f}")
            row_parts.append(time_str)
        lines.append(" & ".join(row_parts) + " \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabularx}")

    # Footnote
    lines.append(r"\vspace{2pt}")
    lines.append(r"\par\raggedright\footnotesize Comp.: completed trials; Prun.: pruned trials; "
                 r"Expl.\%: fraction of search grid explored (completed + pruned); "
                 r"Time: total active tuning time excluding resume-gap outliers.")

    lines.append(r"\end{table}")
    return "\n".join(lines)


def main():
    df = pd.read_csv(ROOT / "scripts" / "tuning_cost.csv")

    # Homogeneous
    homo_models = ["gcn", "gat", "sage"]
    df_homo = df[df["model"].isin(homo_models)]
    tex_homo = build_table(
        df_homo, GRID_HOMO, MODEL_LABELS_HOMO,
        "Phase-A tuning cost for homogeneous models.",
        "tab:tuning-cost-homo"
    )
    (TABLES / "tuning_cost_homo.tex").write_text(tex_homo)
    print(f"Saved: {TABLES / 'tuning_cost_homo.tex'}")

    # Heterogeneous
    hetero_models = ["hgat", "hgcn", "rgcn", "shgn"]
    df_hetero = df[df["model"].isin(hetero_models)]
    tex_hetero = build_table(
        df_hetero, GRID_HETERO, MODEL_LABELS_HETERO,
        "Phase-A tuning cost for heterogeneous models.",
        "tab:tuning-cost-hetero"
    )
    (TABLES / "tuning_cost_hetero.tex").write_text(tex_hetero)
    print(f"Saved: {TABLES / 'tuning_cost_hetero.tex'}")


if __name__ == "__main__":
    main()
