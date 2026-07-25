"""Scorers: produce a single float metric value from (logits, y, mask).

Metrics supported:
  * accuracy        — argmax over class dim
  * roc_auc_binary  — sklearn roc_auc_score on sigmoid(logits)
  * macro_f1        — sklearn f1_score(average="macro"); multi-label aware
  * micro_f1        — sklearn f1_score(average="micro"); multi-label aware
"""
from __future__ import annotations

from typing import Callable

import torch
from sklearn.metrics import f1_score, roc_auc_score

from ..datasets.spec import DatasetSpec

Scorer = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], float]


def accuracy(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    """Top-1 accuracy over `mask`-selected nodes."""
    if mask.sum() == 0:
        return float("nan")
    if logits.dim() != 2:
        raise ValueError(f"accuracy: logits must be [N, C], got {tuple(logits.shape)}")
    pred = logits[mask].argmax(dim=1)
    target = y[mask].long()
    return float((pred == target).float().mean().item())


def roc_auc_binary(
    logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
) -> float:
    """Binary ROC-AUC on sigmoid(logits) over `mask`-selected nodes.

    Accepts logits shaped [N] or [N, 1]. Returns NaN if mask is empty or
    only one class is present in y[mask] (sklearn would raise).
    """
    if mask.sum() == 0:
        return float("nan")
    if logits.dim() == 2:
        if logits.shape[1] != 1:
            raise ValueError(
                f"roc_auc_binary: expected out_dim=1, got {tuple(logits.shape)}"
            )
        logits = logits.squeeze(-1)
    scores = torch.sigmoid(logits[mask]).detach().cpu().numpy()
    target = y[mask].detach().cpu().numpy()
    if len(set(target.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(target, scores))


def get_metric(spec: DatasetSpec) -> Scorer:
    """Return the callable scorer keyed by spec.metric."""
    if spec.metric == "accuracy":
        return accuracy
    if spec.metric == "roc_auc_binary":
        return roc_auc_binary
    if spec.metric == "macro_f1":
        return _f1_scorer("macro", spec.multi_label)
    if spec.metric == "micro_f1":
        return _f1_scorer("micro", spec.multi_label)
    raise ValueError(f"{spec.name}: unknown metric {spec.metric!r}")


def _f1_scorer(average: str, multi_label: bool) -> Scorer:
    """Build a macro/micro-F1 scorer.

    * multi_label: logits/y are [N, C]; predict via sigmoid>0.5 threshold.
    * single-label: logits [N, C], y [N]; predict via argmax.
    """
    def scorer(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
        if mask.sum() == 0:
            return float("nan")
        if multi_label:
            preds = (logits[mask].sigmoid() > 0.5).int().cpu().numpy()
            target = y[mask].int().cpu().numpy()
        else:
            preds = logits[mask].argmax(dim=1).cpu().numpy()
            target = y[mask].long().cpu().numpy()
        return float(f1_score(target, preds, average=average, zero_division=0))

    return scorer


def get_metrics(spec: DatasetSpec) -> dict[str, Scorer]:
    """Return all reporting scorers keyed by metric name (spec.report_metrics)."""
    out: dict[str, Scorer] = {}
    for m in spec.report_metrics:
        if m == "accuracy":
            out[m] = accuracy
        elif m == "roc_auc_binary":
            out[m] = roc_auc_binary
        elif m == "macro_f1":
            out[m] = _f1_scorer("macro", spec.multi_label)
        elif m == "micro_f1":
            out[m] = _f1_scorer("micro", spec.multi_label)
        else:
            raise ValueError(f"{spec.name}: unknown metric {m!r}")
    return out
