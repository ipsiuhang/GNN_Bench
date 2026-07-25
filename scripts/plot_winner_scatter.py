"""Scatter plot: model accuracy per dataset with H_class overlay.

X-axis: datasets sorted by H_class (descending = most homophilic first)
Y-axis (left): test accuracy (%) for GCN, GAT, SAGE (colored + shaped points)
Y-axis (right): H_class (black crosses)

This visualises which model wins at each dataset and how that relates to homophily.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # GNN_Bench/
DISS = ROOT.parent / "dissertation" / "latex"
FIG_DIR = DISS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["gcn", "gat", "sage"]
MODEL_LABELS = {"gcn": "GCN", "gat": "GAT", "sage": "GraphSAGE"}
COLORS = {"gcn": "#1f77b4", "gat": "#ff7f0e", "sage": "#2ca02c"}
MARKERS = {"gcn": "o", "gat": "s", "sage": "^"}


def load_data() -> pd.DataFrame:
    homo = pd.read_csv(ROOT / "scripts" / "homophily_homo.csv").set_index("dataset")

    acc = {}
    for m in MODELS:
        df = pd.read_csv(ROOT / m / "optuna_runs" / "phase_b" / "summary.csv")
        best = df.loc[df.groupby("dataset")["val_mean"].idxmax()].set_index("dataset")["test_mean"]
        acc[m] = best

    acc_df = pd.DataFrame(acc)
    acc_df = acc_df.join(homo[["H_adj"]])
    # Sort by H_adj descending (most homophilic first)
    acc_df = acc_df.sort_values("H_adj", ascending=False)
    return acc_df


def main():
    df = load_data()
    datasets = df.index.tolist()
    x = np.arange(len(datasets))

    fig, ax1 = plt.subplots(figsize=(12, 5))

    # Plot model accuracies on left y-axis
    for model in MODELS:
        y = df[model].values * 100
        ax1.scatter(x, y, c=COLORS[model], marker=MARKERS[model],
                    label=MODEL_LABELS[model], s=80, alpha=0.85,
                    edgecolors="black", linewidths=0.5, zorder=3)

    ax1.set_ylabel("Test Accuracy / ROC-AUC (%)", fontsize=12)
    ax1.set_ylim(25, 100)
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets, rotation=45, ha="right", fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)

    # Plot H_class on right y-axis (black crosses)
    ax2 = ax1.twinx()
    h_adj = df["H_adj"].values
    ax2.scatter(x, h_adj, c="black", marker="x", s=60, linewidths=1.5,
                label=r"$H_{\mathrm{adj}}$", zorder=2)
    ax2.set_ylabel(r"$H_{\mathrm{adj}}$", fontsize=12)
    ax2.set_ylim(-0.3, 1.0)

    # Combined legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=10, ncol=4)

    ax1.set_title("Model Performance and Adjusted Homophily per Dataset", fontsize=13, pad=10)

    plt.tight_layout()
    outpath = FIG_DIR / "homophily_winner.png"
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outpath}")


if __name__ == "__main__":
    main()
