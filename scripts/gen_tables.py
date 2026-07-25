"""Generate LaTeX tables from the computed CSVs.

Reads:
  - tuning_cost.csv  -> dissertation/latex/tables/tuning_cost_homo.tex (Ch 5)
                        dissertation/latex/tables/tuning_cost_hetero.tex (Ch 6)
  - homophily_homo.csv -> dissertation/latex/tables/homophily_homo.tex
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # GNN_Bench/
DISS_TABLES = ROOT.parent / "dissertation" / "latex" / "tables"

GRID_SIZES = {
    "gat": 3840, "gcn": 960, "sage": 1920,
    "hgat": 864, "hgcn": 432, "rgcn": 1296, "shgn": 1728,
}
HOMO_MODELS = ["gcn", "gat", "sage"]
HETERO_MODELS = ["hgat", "hgcn", "rgcn", "shgn"]


def fmt_time(seconds: float) -> str:
    """Format seconds as human-readable: 12.3s, 2.1min, 1.5h."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}min"
    else:
        return f"{seconds/3600:.1f}h"


def gen_tuning_cost_table(models: list[str], datasets: list[str], caption: str, label: str, out_name: str) -> None:
    """Generate a transposed tuning-cost table: datasets as rows, models as column groups."""
    csv_path = ROOT / "scripts" / "tuning_cost.csv"
    with open(csv_path, encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    # Build lookup: (model, dataset) -> row
    lookup = {}
    for r in all_rows:
        lookup[(r["model"], r["dataset"])] = r

    n_models = len(models)
    # Column spec: dataset + n_models groups of 3 (trials, median, total)
    col_spec = "l" + "".join(f">{{\\centering\\arraybackslash}}X" * (n_models * 3))

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\tiny",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{0.8}",
        rf"\begin{{tabularx}}{{\linewidth}}{{{col_spec}}}",
        r"\toprule",
    ]

    # Header row 1: model groupings
    hdr1 = " & " + " & ".join(
        rf"\multicolumn{{3}}{{c}}{{{m.upper()}}}" for m in models
    ) + r" \\"
    lines.append(hdr1)
    # cmidrules
    cmid = ""
    for i in range(n_models):
        start = 2 + i * 3
        end = start + 2
        cmid += rf"\cmidrule(lr){{{start}-{end}}}"
    lines.append(cmid)

    # Header row 2: sub-columns
    sub = "Dataset & " + " & ".join(["Trials & Median & Total"] * n_models) + r" \\"
    lines.append(sub)
    lines.append(r"\midrule")

    # Data rows
    for ds in datasets:
        ds_disp = ds.replace("_", r"\_")
        cells = []
        for m in models:
            r = lookup.get((m, ds))
            if r:
                trials = r["total_trials"]
                median = fmt_time(float(r["median_trial_s"]))
                total = fmt_time(float(r["total_active_min"]) * 60)
                cells.extend([trials, median, total])
            else:
                cells.extend(["--", "--", "--"])
        row = f"{ds_disp} & " + " & ".join(cells) + r" \\"
        lines.append(row)

    lines.extend([
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
    ])

    out = DISS_TABLES / out_name
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


def gen_tuning_cost() -> None:
    HOMO_DATASETS = [
        "cora", "citeseer", "pubmed",
        "computers", "photo", "cs", "physics",
        "texas", "wisconsin", "cornell", "actor",
        "chameleon_filtered", "squirrel_filtered",
        "roman_empire", "amazon_ratings",
        "questions", "minesweeper", "tolokers",
    ]
    HETERO_DATASETS = ["acm", "dblp", "imdb"]

    gen_tuning_cost_table(
        HOMO_MODELS,
        HOMO_DATASETS,
        "Phase-A tuning cost for homogeneous models: trials explored, median per-trial "
        "wall-clock time, and total active tuning time (excluding resume-gap outliers).",
        "tab:tuning-cost-homo",
        "tuning_cost_homo.tex",
    )
    gen_tuning_cost_table(
        HETERO_MODELS,
        HETERO_DATASETS,
        "Phase-A tuning cost for heterogeneous models: trials explored, median per-trial "
        "wall-clock time, and total active tuning time (excluding resume-gap outliers).",
        "tab:tuning-cost-hetero",
        "tuning_cost_hetero.tex",
    )


def gen_homophily() -> None:
    csv_path = ROOT / "scripts" / "homophily_homo.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Homophily measures for the 18 homogeneous datasets. $H_{\mathrm{edge}}$: edge homophily; $H_{\mathrm{node}}$: node homophily; $H_{\mathrm{class}}$: class homophily; $H_{\mathrm{adj}}$: adjusted homophily; LI: label informativeness. See \S\ref{sec:homophily-measures} for definitions.}",
        r"\label{tab:homophily-homo}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\linewidth}{l>{\centering\arraybackslash}X>{\centering\arraybackslash}X>{\centering\arraybackslash}X>{\centering\arraybackslash}X>{\centering\arraybackslash}X}",
        r"\toprule",
        r"Dataset & $H_{\mathrm{edge}}$ & $H_{\mathrm{node}}$ & $H_{\mathrm{class}}$ & $H_{\mathrm{adj}}$ & LI \\",
        r"\midrule",
    ]

    for r in rows:
        dataset = r["dataset"].replace("_", r"\_")
        lines.append(
            f"{dataset} & {r['H_edge']} & {r['H_node']} & {r['H_class']} & {r['H_adj']} & {r['LI']} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
    ])

    out = DISS_TABLES / "homophily_homo.tex"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    gen_tuning_cost()
    gen_homophily()
