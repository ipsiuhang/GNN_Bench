"""Spearman rank correlation between homophily measures and model accuracy.

Answers two questions:
1. Which homophily measure is most informative for predicting model accuracy?
2. Is the best measure model-specific?

Outputs:
  - dissertation/latex/figures/homophily_heatmap.pdf  (3x5 heatmap of Spearman rho)
  - dissertation/latex/figures/homophily_scatter.pdf  (best measure vs accuracy, 3 models)
  - stdout: correlation matrix + p-values
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]  # GNN_Bench/
DISS = ROOT.parent / "dissertation" / "latex"
FIG_DIR = DISS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["gcn", "gat", "sage"]
MEASURES = ["H_edge", "H_node", "H_class", "H_adj", "LI"]
MODEL_LABELS = {"gcn": "GCN", "gat": "GAT", "sage": "GraphSAGE"}
MEASURE_LABELS = {
    "H_edge": r"$H_{\mathrm{edge}}$",
    "H_node": r"$H_{\mathrm{node}}$",
    "H_class": r"$H_{\mathrm{class}}$",
    "H_adj": r"$H_{\mathrm{adj}}$",
    "LI": "LI",
}


def load_data() -> pd.DataFrame:
    """Merge homophily CSV with phase_b best test_mean per model."""
    homo = pd.read_csv(ROOT / "scripts" / "homophily_homo.csv")
    homo = homo.set_index("dataset")

    rows = []
    for model in MODELS:
        csv_path = ROOT / model / "optuna_runs" / "phase_b" / "summary.csv"
        df = pd.read_csv(csv_path)
        # Phase-B re-evaluates top-k; the reported config is the one with
        # best Phase-B validation (max val_mean), which may be rank 1, 2, or 3.
        best = df.loc[df.groupby("dataset")["val_mean"].idxmax()].set_index("dataset")["test_mean"]
        for ds in best.index:
            rows.append({"dataset": ds, "model": model, "test_mean": best[ds]})

    acc = pd.DataFrame(rows).pivot(index="dataset", columns="model", values="test_mean")
    acc.columns = [f"{m}_acc" for m in MODELS]

    merged = homo.join(acc, how="inner")
    return merged


def compute_correlations(df: pd.DataFrame):
    """Compute 3x5 Spearman correlation matrix + p-values."""
    rho_matrix = np.zeros((len(MODELS), len(MEASURES)))
    p_matrix = np.zeros((len(MODELS), len(MEASURES)))

    for i, model in enumerate(MODELS):
        acc = df[f"{model}_acc"].values
        for j, measure in enumerate(MEASURES):
            rho, p = spearmanr(df[measure].values, acc)
            rho_matrix[i, j] = rho
            p_matrix[i, j] = p

    return rho_matrix, p_matrix


def plot_heatmap(rho_matrix, p_matrix, outpath):
    """3x5 heatmap with rho values and significance markers."""
    fig, ax = plt.subplots(figsize=(7, 3))

    # Diverging colormap centered at 0
    im = ax.imshow(rho_matrix, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")

    # Annotate cells
    for i in range(len(MODELS)):
        for j in range(len(MEASURES)):
            rho = rho_matrix[i, j]
            p = p_matrix[i, j]
            marker = ""
            if p < 0.01:
                marker = "**"
            elif p < 0.05:
                marker = "*"
            color = "white" if abs(rho) > 0.7 else "black"
            ax.text(j, i, f"{rho:.2f}{marker}", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=color)

    ax.set_xticks(range(len(MEASURES)))
    ax.set_xticklabels([MEASURE_LABELS[m] for m in MEASURES], fontsize=11)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=11)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(r"Spearman $\rho$", fontsize=10)

    ax.set_title(r"Homophily–Accuracy Spearman Correlation (* $p<0.05$, ** $p<0.01$)",
                 fontsize=11, pad=10)

    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


def plot_scatter(df, best_measure, outpath):
    """Scatter: best homophily measure (x) vs accuracy (y), 3 models."""
    fig, ax = plt.subplots(figsize=(6, 4.5))

    colors = {"gcn": "#1f77b4", "gat": "#ff7f0e", "sage": "#2ca02c"}
    markers = {"gcn": "o", "gat": "s", "sage": "^"}

    x = df[best_measure].values

    for model in MODELS:
        y = df[f"{model}_acc"].values * 100  # to percentage
        ax.scatter(x, y, c=colors[model], marker=markers[model],
                   label=MODEL_LABELS[model], s=60, alpha=0.8, edgecolors="black",
                   linewidths=0.5, zorder=3)

        # Linear trend line
        z = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, np.polyval(z, x_line), c=colors[model],
                linestyle="--", alpha=0.5, linewidth=1.5, zorder=2)

    ax.set_xlabel(MEASURE_LABELS[best_measure], fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title(f"Accuracy vs {MEASURE_LABELS[best_measure]}", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


def main():
    df = load_data()
    print(f"\nMerged data: {len(df)} datasets x {len(MODELS)} models\n")
    print(df[[*MEASURES, *[f"{m}_acc" for m in MODELS]]].to_string())

    rho_matrix, p_matrix = compute_correlations(df)

    # Print correlation table
    print("\n\nSpearman Rank Correlation (rho)")
    print("-" * 60)
    header = f"{'Model':<12}" + "".join(f"{MEASURE_LABELS[m]:>14}" for m in MEASURES)
    print(header)
    for i, model in enumerate(MODELS):
        row = f"{MODEL_LABELS[model]:<12}"
        for j in range(len(MEASURES)):
            rho = rho_matrix[i, j]
            p = p_matrix[i, j]
            marker = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            row += f"{rho:>10.3f}{marker:<4}"
        print(row)

    print("\n\nP-values")
    print("-" * 60)
    print(header)
    for i, model in enumerate(MODELS):
        row = f"{MODEL_LABELS[model]:<12}"
        for j in range(len(MEASURES)):
            row += f"{p_matrix[i, j]:>14.4f}"
        print(row)

    # Find best measure per model
    print("\n\nBest measure per model (highest |rho|):")
    for i, model in enumerate(MODELS):
        best_j = np.argmax(np.abs(rho_matrix[i]))
        print(f"  {MODEL_LABELS[model]:<12}: {MEASURES[best_j]} "
              f"(rho={rho_matrix[i, best_j]:.3f}, p={p_matrix[i, best_j]:.4f})")

    # Overall best measure (highest mean |rho| across models)
    mean_abs_rho = np.mean(np.abs(rho_matrix), axis=0)
    best_overall = MEASURES[np.argmax(mean_abs_rho)]
    print(f"\nOverall most informative measure: {best_overall} "
          f"(mean |rho| = {mean_abs_rho.max():.3f})")

    # Generate figures
    plot_heatmap(rho_matrix, p_matrix, FIG_DIR / "homophily_heatmap.png")
    plot_scatter(df, best_overall, FIG_DIR / "homophily_scatter.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
