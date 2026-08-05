"""Shared training loop for homogeneous node-classification models.

Every homo model package (``gcn``, ``gat``, ``sage``) builds its own
``nn.Module`` + a zero-arg ``forward_fn`` that returns node logits
``[N, C]`` (or ``[N, 1]`` for binary BCE); this module owns the common
training mechanics so the loop is implemented once:

  * optional CUDA memory-fraction cap (0.92) to force clean OOMs
  * Adam optimiser from ``lr`` / ``weight_decay``
  * Early stop on **validation loss**, patience-bounded
  * Snapshot primary metric on val and test at the lowest-val-loss epoch

The returned dict is consumed by the tuning harness; homogeneous Phase-A
optimises ``best_val_metric`` (maximize) while early-stopping still uses
val loss (same protocol as the pre-refactor per-model trainers).
"""
from __future__ import annotations

import random
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from gnn_bench.datasets.spec import DatasetSpec
from gnn_bench.device import ensure_cuda_available
from gnn_bench.metrics.loss import get_loss
from gnn_bench.metrics.scorer import get_metric


def set_seed(seed: int) -> None:
    """Seed all RNGs used by training. Lenient CUDA determinism."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def maybe_cap_cuda_memory(
    device: torch.device, *, fraction: float = 0.92
) -> None:
    """Cap per-process VRAM so over-budget cells raise clean OOM.

    On Windows WDDM, exceeding VRAM can silently spill to system RAM
    (~10–25× slowdown). Matching the pre-refactor GAT/SAGE trainers and
    ``gnn_bench.hetero.train``.

    Also fails fast when CUDA was requested but this PyTorch build is
    CPU-only (common after bare ``uv pip install -e .`` from PyPI).
    """
    if device.type != "cuda":
        return
    ensure_cuda_available()
    try:
        dev_idx = (
            device.index if device.index is not None
            else torch.cuda.current_device()
        )
        torch.cuda.set_per_process_memory_fraction(fraction, device=dev_idx)
    except (RuntimeError, AssertionError, ValueError):
        pass
    torch.cuda.empty_cache()


def shape_target_for_loss(
    y: torch.Tensor, logits: torch.Tensor, loss_kind: str
) -> torch.Tensor:
    """Match BCE target shape to logits ([N] or [N, 1]); pass through for CE."""
    if loss_kind != "bce_logits":
        return y
    if logits.dim() == 2 and logits.shape[1] == 1:
        return y.float().view(-1, 1)
    return y.float()


def run_homo_training(
    *,
    model: nn.Module,
    forward_fn: Callable[[], torch.Tensor],
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    spec: DatasetSpec,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
) -> dict[str, Any]:
    """Train ``model`` with val-loss early stopping; snapshot primary metric.

    Args:
        model: module being optimised (``.train()`` / ``.eval()`` + params).
        forward_fn: zero-arg closure returning logits for the full graph.
        y / masks: labels and 1-D bool masks on the same device as the model.
        spec: dataset spec (loss + primary metric).
        lr, weight_decay, max_epochs, patience: optimisation budget.

    Returns:
        dict with ``best_val_loss``, ``best_val_metric``, ``test_at_best_val``,
        ``status``, ``epoch_at_best_val``, ``epochs_run``, ``elapsed_sec``.
    """
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay,
    )
    loss_fn = get_loss(spec)
    metric_fn = get_metric(spec)

    best_val_loss = float("inf")
    best_test = float("nan")
    best_val_metric = float("nan")
    best_epoch = -1
    bad = 0
    status = "max_epochs"
    t0 = time.perf_counter()
    epochs_run = 0

    for ep in range(max_epochs):
        epochs_run = ep + 1
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = forward_fn()
        y_train = shape_target_for_loss(
            y[train_mask], logits[train_mask], spec.loss_kind
        )
        train_loss = loss_fn(logits[train_mask], y_train)
        if not torch.isfinite(train_loss):
            status = "nan"
            break
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = forward_fn()
            y_val = shape_target_for_loss(
                y[val_mask], logits[val_mask], spec.loss_kind
            )
            val_loss_t = loss_fn(logits[val_mask], y_val)
            val_loss = float(val_loss_t.item())
            val_metric = metric_fn(logits, y, val_mask)
            test_metric = metric_fn(logits, y, test_mask)

        if not (val_loss == val_loss):  # NaN guard
            status = "nan"
            break

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_metric = val_metric
            best_test = test_metric
            best_epoch = ep
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                status = "patience"
                break
    else:
        status = "max_epochs"

    elapsed = time.perf_counter() - t0
    return {
        "best_val_loss": float(best_val_loss)
        if best_val_loss != float("inf") else float("nan"),
        "best_val_metric": float(best_val_metric),
        "test_at_best_val": float(best_test),
        "epoch_at_best_val": int(best_epoch),
        "epochs_run": int(epochs_run),
        "status": status,
        "elapsed_sec": float(elapsed),
    }
