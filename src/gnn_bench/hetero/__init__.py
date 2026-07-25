"""Shared infrastructure for HGB-style heterogeneous GNN models.

Exposes:
  * :class:`InputProjection` — per-node-type feature/identity projection.
  * :func:`run_hetero_training` — common val-loss early-stopping train loop.
  * :func:`load_hetero_context` — load a dataset and build the device-resident
    HGB homogeneous view used by the homo-view models.
  * :class:`HeteroContext` — the device-resident tensors returned above.
  * :func:`set_seed` — RNG seeding with lenient CUDA determinism.
"""
from __future__ import annotations

from .input_proj import InputProjection
from .train import HeteroContext, load_hetero_context, run_hetero_training, set_seed

__all__ = [
    "InputProjection",
    "HeteroContext",
    "load_hetero_context",
    "run_hetero_training",
    "set_seed",
]
