"""Shared training loop for HGB-style heterogeneous node classification.

Every hetero model package (``hgcn``, ``hgat``, ``rgcn``, ``shgn``, ``han``)
builds its own ``nn.Module`` + a zero-arg ``forward_fn`` that returns
target-node logits ``[N_target, C]``; this module owns the common training
mechanics so the loop is implemented once:

  * Adam optimiser from ``lr`` / ``weight_decay``.
  * Early stop on **validation loss** (HGB protocol), patience-bounded.
  * Snapshot micro-F1 / macro-F1 on val and test at the lowest-val-loss epoch.
  * Multi-label aware (IMDB): BCE-with-logits on ``[N, C]`` float targets.

The returned dict is consumed by the tuning harness; the hetero sweeps
optimise (and prune on) ``best_val_loss`` with a ``minimize`` direction, while
``best_val_metric`` (micro-F1) and the macro/test fields are reported.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from gnn_bench.datasets._loaders import HomoView, to_homogeneous
from gnn_bench.datasets.loader import get_dataset
from gnn_bench.datasets.spec import DatasetSpec
from gnn_bench.device import ensure_cuda_available
from gnn_bench.metrics.loss import get_loss
from gnn_bench.metrics.scorer import _f1_scorer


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


@dataclass
class HeteroContext:
    """Device-resident tensors for one (dataset, split) ready for training.

    ``y`` and the masks are GLOBAL over the homogeneous view's ``N`` nodes;
    the masks are ``True`` only on the contiguous target-type block, so a model
    that emits ``[N, C]`` logits can be scored/optimised directly with no
    target-slicing.
    """
    spec: DatasetSpec
    view: HomoView
    features_list: list[torch.Tensor]
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    y: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor


def load_hetero_context(
    name: str, data_root: str, split_idx: int, device: torch.device
) -> HeteroContext:
    """Load a dataset, build the HGB homogeneous view, and move it to device.

    Data loading uses ``seed=split_idx`` so the val carve is stable per
    (name, split_idx), independent of the model seed.
    """
    # Cap the per-process allocator (matches the homogeneous gat/sage
    # trainers at 0.92). Without it, an over-budget allocation on Windows
    # silently spills to system RAM over PCIe -- the trial doesn't OOM, it
    # just runs ~10-25x slower. The cap forces a clean
    # ``torch.cuda.OutOfMemoryError`` that propagates to tune.py's except
    # branch, which records it as OOM and steers TPE away (PRUNED). Idempotent
    # across trials (PyTorch tracks the cap per process).
    # Also fail fast on CPU-only torch when --device cuda was requested.
    if device.type == "cuda":
        ensure_cuda_available()
        try:
            dev_idx = (device.index if device.index is not None
                       else torch.cuda.current_device())
            torch.cuda.set_per_process_memory_fraction(0.92, device=dev_idx)
        except (RuntimeError, AssertionError, ValueError):
            pass  # older torch or unusual device config may not support it
        torch.cuda.empty_cache()
    prepared = get_dataset(name, root=data_root, split_idx=split_idx, seed=split_idx)
    spec = prepared.spec
    view = to_homogeneous(prepared.data, spec.target_type)
    features_list = [f.to(device) for f in view.features_list]
    return HeteroContext(
        spec=spec,
        view=view,
        features_list=features_list,
        edge_index=view.edge_index.to(device),
        edge_type=view.edge_type.to(device),
        y=view.y.to(device),
        train_mask=view.train_mask.to(device),
        val_mask=view.val_mask.to(device),
        test_mask=view.test_mask.to(device),
    )


def _shape_target_for_loss(
    y: torch.Tensor, logits: torch.Tensor, loss_kind: str
) -> torch.Tensor:
    """Match BCE target shape/dtype to logits; pass through for cross-entropy."""
    if loss_kind != "bce_logits":
        return y
    if logits.dim() == 2 and logits.shape[1] == 1:
        return y.float().view(-1, 1)
    return y.float()


def run_hetero_training(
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
    """Train ``model`` to minimum validation loss and report F1 snapshots.

    Args:
        model: the module being optimised (used for ``.train()`` / ``.eval()``
            and as the optimiser parameter source).
        forward_fn: zero-arg closure returning target-node logits
            ``[N_target, C]`` for the current ``model`` state.
        y: target labels ``[N_target]`` (long, CE) or ``[N_target, C]``
            (float, multi-label BCE).
        train_mask / val_mask / test_mask: 1-D bool masks over target nodes.
        spec: dataset spec (loss kind, multi-label flag).
        lr, weight_decay, max_epochs, patience: optimisation budget.

    Returns:
        dict with ``best_val_loss``, ``best_val_metric`` (micro-F1),
        ``best_val_macro``, ``test_at_best_val`` (test micro-F1),
        ``test_macro``, ``status``, ``epoch_at_best_val``, ``epochs_run``,
        ``elapsed_sec``.
    """
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    loss_fn = get_loss(spec)
    micro_fn = _f1_scorer("micro", spec.multi_label)
    macro_fn = _f1_scorer("macro", spec.multi_label)

    best_val_loss = float("inf")
    best_val_micro = float("nan")
    best_val_macro = float("nan")
    best_test_micro = float("nan")
    best_test_macro = float("nan")
    best_epoch = -1
    bad = 0
    status = "max_epochs"
    epochs_run = 0
    t0 = time.perf_counter()

    for ep in range(max_epochs):
        epochs_run = ep + 1
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = forward_fn()
        y_train = _shape_target_for_loss(y[train_mask], logits[train_mask],
                                         spec.loss_kind)
        train_loss = loss_fn(logits[train_mask], y_train)
        if not torch.isfinite(train_loss):
            status = "nan"
            break
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = forward_fn()
            y_val = _shape_target_for_loss(y[val_mask], logits[val_mask],
                                           spec.loss_kind)
            val_loss = float(loss_fn(logits[val_mask], y_val).item())
            if not (val_loss == val_loss):  # NaN guard
                status = "nan"
                break
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_micro = micro_fn(logits, y, val_mask)
                best_val_macro = macro_fn(logits, y, val_mask)
                best_test_micro = micro_fn(logits, y, test_mask)
                best_test_macro = macro_fn(logits, y, test_mask)
                best_epoch = ep
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    status = "patience"
                    break

    elapsed = time.perf_counter() - t0
    return {
        "best_val_loss": float(best_val_loss)
        if best_val_loss != float("inf") else float("nan"),
        "best_val_metric": float(best_val_micro),
        "best_val_macro": float(best_val_macro),
        "test_at_best_val": float(best_test_micro),
        "test_macro": float(best_test_macro),
        "epoch_at_best_val": int(best_epoch),
        "epochs_run": int(epochs_run),
        "elapsed_sec": float(elapsed),
        "status": status,
    }
