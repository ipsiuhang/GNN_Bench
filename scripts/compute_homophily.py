"""Compute homophily measures for all homogeneous datasets.

17 datasets, 5 measures:
  - Edge Homophily (H_edge)
  - Node Homophily (H_node)
  - Class Homophily (H_class)
  - Adjusted Homophily (H_adj)
  - Label Informativeness (LI)

Heterogeneous datasets (ACM, DBLP, IMDB) are excluded: the H² index depends
on metapath selection, which is a subjective modelling choice.

Outputs:
  - homophily_homo.csv
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]  # GNN_Bench/
sys.path.insert(0, str(ROOT / "src"))

from gnn_bench.datasets.loader import get_dataset
from gnn_bench.datasets.registry import get_spec

HOMO_DATASETS = [
    "cora", "citeseer", "pubmed",
    "computers", "photo", "cs", "physics",
    "texas", "wisconsin", "cornell", "actor",
    "chameleon_filtered", "squirrel_filtered",
    "roman_empire", "amazon_ratings",
    "questions", "minesweeper", "tolokers",
]


# ---------------------------------------------------------------------------
# Homogeneous homophily measures
# ---------------------------------------------------------------------------

def _edge_homophily(y: np.ndarray, edge_index: np.ndarray) -> float:
    """H_edge = |{(u,v) in E : y_u = y_v}| / |E|."""
    src, dst = edge_index
    same = (y[src] == y[dst]).sum()
    total = len(src)
    return float(same) / total if total > 0 else 0.0


def _node_homophily(y: np.ndarray, edge_index: np.ndarray, num_nodes: int) -> float:
    """H_node = (1/|V|) sum_v |{u in N(v): y_u = y_v}| / d(v).  Exclude degree-0."""
    src, dst = edge_index
    same = (y[src] == y[dst]).astype(float)
    # Accumulate per-node same-count and degree
    same_count = np.zeros(num_nodes)
    degree = np.zeros(num_nodes)
    np.add.at(same_count, dst, same)
    np.add.at(degree, dst, 1)
    mask = degree > 0
    if mask.sum() == 0:
        return 0.0
    return float((same_count[mask] / degree[mask]).mean())


def _class_homophily(y: np.ndarray, edge_index: np.ndarray, num_classes: int) -> float:
    """H_class = (1/C) sum_k (intra-class edges in k) / (total possible intra-class pairs in k).

    Following Pei et al. (2020) definition: for each class k, the ratio of
    edges connecting two nodes of class k to the total number of edges that
    could possibly connect two nodes of class k (i.e., sum of degrees of
    class-k nodes).
    """
    src, dst = edge_index
    classes = np.unique(y)
    scores = []
    for k in classes:
        mask_k = (y == k)
        # Edges where both endpoints are class k
        both_k = (mask_k[src] & mask_k[dst]).sum()
        # Total degree of class-k nodes
        D_k = mask_k[src].sum() + mask_k[dst].sum()
        if D_k > 0:
            scores.append(float(both_k) / float(D_k))
    return float(np.mean(scores)) if scores else 0.0


def _adjusted_homophily(y: np.ndarray, edge_index: np.ndarray, num_classes: int) -> float:
    """H_adj = (H_edge - sum_k (D_k / 2|E|)^2) / (1 - sum_k (D_k / 2|E|)^2)."""
    h_edge = _edge_homophily(y, edge_index)
    src, dst = edge_index
    num_edges = len(src)
    # D_k = total degree of class k nodes (sum of in + out degrees)
    classes = np.unique(y)
    sum_sq = 0.0
    for k in classes:
        mask_k = (y == k)
        D_k = mask_k[src].sum() + mask_k[dst].sum()
        sum_sq += (D_k / (2 * num_edges)) ** 2
    denom = 1 - sum_sq
    if abs(denom) < 1e-12:
        return 0.0
    return (h_edge - sum_sq) / denom


def _label_informativeness(y: np.ndarray, edge_index: np.ndarray) -> float:
    """LI = 2 * I(y_u; y_v) / (H(y_u) + H(y_v)).

    Mutual information between labels of connected nodes, normalised by
    average entropy.
    """
    src, dst = edge_index
    y_u = y[src]
    y_v = y[dst]
    classes = np.unique(y)
    C = len(classes)
    # Joint distribution P(y_u, y_v)
    joint = np.zeros((C, C))
    for i, cu in enumerate(classes):
        for j, cv in enumerate(classes):
            joint[i, j] = ((y_u == cu) & (y_v == cv)).sum()
    joint /= joint.sum()
    # Marginals
    p_u = joint.sum(axis=1)
    p_v = joint.sum(axis=0)
    # Entropies
    def entropy(p):
        p = p[p > 0]
        return -np.sum(p * np.log(p))
    H_u = entropy(p_u)
    H_v = entropy(p_v)
    if H_u + H_v < 1e-12:
        return 0.0
    # Mutual information
    mi = 0.0
    for i in range(C):
        for j in range(C):
            if joint[i, j] > 0 and p_u[i] > 0 and p_v[j] > 0:
                mi += joint[i, j] * math.log(joint[i, j] / (p_u[i] * p_v[j]))
    return 2 * mi / (H_u + H_v)


def compute_homo_homophily(name: str, data_root: str = "./data") -> dict:
    """Compute all 5 homophily measures for a homogeneous dataset."""
    prepared = get_dataset(name, root=data_root, split_idx=0, seed=0)
    data = prepared.data
    y = data.y.numpy()
    edge_index = data.edge_index.numpy()
    num_nodes = data.num_nodes
    num_classes = int(y.max()) + 1
    # Make undirected (if not already) — homophily measures assume undirected
    # For datasets that are already undirected this is a no-op
    return {
        "dataset": name,
        "num_nodes": num_nodes,
        "num_edges": edge_index.shape[1],
        "num_classes": num_classes,
        "H_edge": round(_edge_homophily(y, edge_index), 4),
        "H_node": round(_node_homophily(y, edge_index, num_nodes), 4),
        "H_class": round(_class_homophily(y, edge_index, num_classes), 4),
        "H_adj": round(_adjusted_homophily(y, edge_index, num_classes), 4),
        "LI": round(_label_informativeness(y, edge_index), 4),
    }


def main() -> None:
    data_root = str(ROOT / "data")
    # Homogeneous
    homo_rows = []
    for name in HOMO_DATASETS:
        try:
            row = compute_homo_homophily(name, data_root)
            homo_rows.append(row)
            print(f"  {name:20s} H_edge={row['H_edge']:.4f} H_node={row['H_node']:.4f} "
                  f"H_class={row['H_class']:.4f} H_adj={row['H_adj']:.4f} LI={row['LI']:.4f}")
        except Exception as e:
            print(f"  {name:20s} ERROR: {e}")

    out_homo = ROOT / "scripts" / "homophily_homo.csv"
    if homo_rows:
        with open(out_homo, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=homo_rows[0].keys())
            w.writeheader()
            w.writerows(homo_rows)
    print(f"\nWrote {out_homo} ({len(homo_rows)} rows)")


if __name__ == "__main__":
    main()
