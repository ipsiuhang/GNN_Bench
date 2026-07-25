"""GCN-specific search space for the tuning harness.

The 5-D categorical grid is intentionally kept small (960 cells) to
make TPE + plateau-stop tractable and to keep the search interpretable.
Type-correct: ``num_layers`` / ``hidden_dim`` are ints so the model
constructor receives ints (no float coercion at the boundary).
"""
from __future__ import annotations

from gnn_bench.tuning import CategoricalGridSpace


def gcn_space() -> CategoricalGridSpace:
    """Return the canonical GCN Phase-A search space (4*3*5*4*4 = 960)."""
    return CategoricalGridSpace(axes=(
        ("num_layers",   (1, 2, 3, 4)),
        ("hidden_dim",   (64, 256, 512)),
        ("dropout",      (0.1, 0.3, 0.5, 0.7, 0.9)),
        ("lr",           (1e-2, 1e-3, 1e-4, 1e-5)),
        ("weight_decay", (1e-2, 1e-3, 1e-4, 1e-5)),
    ))
