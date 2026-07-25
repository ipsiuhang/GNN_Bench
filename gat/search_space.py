"""GAT-specific search space for the tuning harness.

Mirrors ``gcn.search_space.gcn_space()`` axis-for-axis and adds a
single new axis ``heads``. All combinations of ``(hidden_dim, heads)``
satisfy ``hidden_dim % heads == 0`` so the per-head channel count
``hidden_dim // heads`` is integral.

Grid cardinality: 4 * 3 * 4 * 5 * 4 * 4 = 3840 cells.
Optuna budget is unchanged from GCN: ``n_startup_trials=50`` is sized
by the rule ``n_startup >= k * max(axis_cardinality)`` with ``k=10`` and
``max(axis_cardinality) == 5`` (the dropout axis), which holds equally
for both GCN (960 cells) and GAT (3840 cells).
"""
from __future__ import annotations

from gnn_bench.tuning import CategoricalGridSpace


def gat_space() -> CategoricalGridSpace:
    """Return the canonical GAT Phase-A search space (4*3*4*5*4*4 = 3840)."""
    return CategoricalGridSpace(axes=(
        ("num_layers",   (1, 2, 3, 4)),
        ("hidden_dim",   (64, 256, 512)),
        ("heads",        (1, 2, 4, 8)),
        ("dropout",      (0.1, 0.3, 0.5, 0.7, 0.9)),
        ("lr",           (1e-2, 1e-3, 1e-4, 1e-5)),
        ("weight_decay", (1e-2, 1e-3, 1e-4, 1e-5)),
    ))
