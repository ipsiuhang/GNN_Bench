"""HGCN Phase-A search space.

Base axes from the trimmed shared base (see ``gnn_bench.hetero.search_base``).
HGCN adds no model-specific axes, so its grid is exactly the shared base:
3*3*4*4*3 = 432 cells.
"""
from __future__ import annotations

from gnn_bench.hetero.search_base import hetero_space
from gnn_bench.tuning import CategoricalGridSpace


def hgcn_space() -> CategoricalGridSpace:
    return hetero_space()
