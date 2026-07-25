"""GraphSAGE-specific search space for the tuning harness.

Mirrors ``gcn.search_space.gcn_space()`` axis-for-axis and adds a
single new axis ``aggr`` (the GraphSAGE-defining neighbor
aggregator). The ``lstm`` aggregator is deliberately omitted: it
requires per-node neighbor permutation (slow, scales poorly) and the
Hamilton et al. 2017 paper itself reports it rarely beats mean/max.

Grid cardinality: 4 * 3 * 2 * 5 * 4 * 4 = 1920 cells.
Optuna budget is unchanged from GCN/GAT: ``n_startup_trials=50`` is
sized by ``n_startup >= 10 * max(axis_cardinality)`` with
``max == 5`` (the dropout axis), which holds for SAGE too.
"""
from __future__ import annotations

from gnn_bench.tuning import CategoricalGridSpace


def sage_space() -> CategoricalGridSpace:
    """Return the canonical SAGE Phase-A search space (4*3*2*5*4*4 = 1920)."""
    return CategoricalGridSpace(axes=(
        ("num_layers",   (1, 2, 3, 4)),
        ("hidden_dim",   (64, 256, 512)),
        ("aggr",         ("mean", "max")),
        ("dropout",      (0.1, 0.3, 0.5, 0.7, 0.9)),
        ("lr",           (1e-2, 1e-3, 1e-4, 1e-5)),
        ("weight_decay", (1e-2, 1e-3, 1e-4, 1e-5)),
    ))
