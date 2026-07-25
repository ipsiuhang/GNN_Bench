"""Shared Phase-A base grid for the heterogeneous (HGB) models.

The base axes derive from the canonical homogeneous GCN grid but are
**deliberately trimmed** to keep the HGB sweep tractable: ``dropout`` drops the
extreme 0.9 and ``weight_decay`` drops the over-regularising 1e-2. ``lr`` keeps
all four values (incl. the slow-converging 1e-5, retained by choice).
``num_layers`` drops 4 (over-smoothing past 2-3 layers) and ``hidden_dim`` uses
``{64, 128, 256}`` (the heavy 512 width is dropped). Net base grid:
``3*3*4*4*3 = 432`` cells. Every HGB model shares this base; only its
*model-specific* axes (e.g. ``heads``, ``num_bases``, ``edge_emb_dim``,
``beta``) are appended on top.

The library must not import from the ``gcn/`` package, so the base values are
duplicated here by intent; this module is the single source of truth for the
heterogeneous base.
"""
from __future__ import annotations

from gnn_bench.tuning import CategoricalGridSpace

Axis = tuple[str, tuple]

# Trimmed Phase-A base grid: 3*3*4*4*3 = 432 (num_layers drops 4, hidden_dim
# {64,128,256} drops 512; dropout drops 0.9, weight_decay drops 1e-2; lr keeps
# all four values; see module docstring).
BASE_AXES: tuple[Axis, ...] = (
    ("num_layers",   (1, 2, 3)),
    ("hidden_dim",   (64, 128, 256)),
    ("dropout",      (0.1, 0.3, 0.5, 0.7)),
    ("lr",           (1e-2, 1e-3, 1e-4, 1e-5)),
    ("weight_decay", (1e-3, 1e-4, 1e-5)),
)


def hetero_space(*extra_axes: Axis) -> CategoricalGridSpace:
    """Return the shared base grid with any model-specific axes appended.

    Args:
        *extra_axes: model-specific ``(name, values)`` axes (order preserved,
            appended after the base axes).
    """
    return CategoricalGridSpace(axes=BASE_AXES + tuple(extra_axes))
