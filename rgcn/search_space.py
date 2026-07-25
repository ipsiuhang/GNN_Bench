"""R-GCN Phase-A search space.

Base axes from the trimmed shared base (see ``gnn_bench.hetero.search_base``).
Model-specific axis: ``num_bases`` (relation-weight basis decomposition).
432 * 3 = 1296 cells.
"""
from __future__ import annotations

from gnn_bench.hetero.search_base import hetero_space
from gnn_bench.tuning import CategoricalGridSpace


def rgcn_space() -> CategoricalGridSpace:
    return hetero_space(
        ("num_bases", (2, 4, 8)),
    )
