"""Simple-HGN Phase-A search space.

Base axes from the trimmed shared base (see ``gnn_bench.hetero.search_base``).
Model-specific axes: ``heads``, ``edge_emb_dim``; ``beta`` (residual
edge-attention mixing) is fixed at the Simple-HGN default 0.05.
432 * 2 * 2 * 1 = 1728 cells.
"""
from __future__ import annotations

from gnn_bench.hetero.search_base import hetero_space
from gnn_bench.tuning import CategoricalGridSpace


def shgn_space() -> CategoricalGridSpace:
    return hetero_space(
        ("heads",        (4, 8)),
        ("edge_emb_dim", (32, 64)),
        ("beta",         (0.05,)),
    )
