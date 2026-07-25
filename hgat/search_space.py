"""HGAT Phase-A search space.

Base axes from the trimmed shared base (see ``gnn_bench.hetero.search_base``).
Model-specific axis: ``heads``. Effective layer width is ``hidden_dim * heads``,
so wide+many-head cells are heavy but the val-loss objective steers TPE away
from configs that don't generalise.
432 * 2 = 864 cells.
"""
from __future__ import annotations

from gnn_bench.hetero.search_base import hetero_space
from gnn_bench.tuning import CategoricalGridSpace


def hgat_space() -> CategoricalGridSpace:
    return hetero_space(
        ("heads", (4, 8)),
    )
