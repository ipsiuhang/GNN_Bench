"""Shared infrastructure for homogeneous GNN model packages.

Exposes:
  * :func:`set_seed` — RNG seeding with lenient CUDA determinism.
  * :func:`maybe_cap_cuda_memory` — VRAM fraction cap for clean OOMs.
  * :func:`run_homo_training` — common val-loss early-stopping train loop.
"""
from __future__ import annotations

from .train import maybe_cap_cuda_memory, run_homo_training, set_seed

__all__ = [
    "set_seed",
    "maybe_cap_cuda_memory",
    "run_homo_training",
]
