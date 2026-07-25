"""HAN Phase-A search space.

Base axes mirror the homogeneous GCN grid (see
``gnn_bench.hetero.search_base``). Model-specific axis: ``heads``. HAN runs one
GAT per metapath, so width scales with metapath count; the val-loss objective
steers TPE away from over-wide cells. 960 * 2 = 1920 cells.
"""
from __future__ import annotations

from gnn_bench.hetero.search_base import hetero_space
from gnn_bench.tuning import CategoricalGridSpace


def han_space() -> CategoricalGridSpace:
    return hetero_space(
        ("heads", (4, 8)),
    )
