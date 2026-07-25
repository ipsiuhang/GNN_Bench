"""Apply edge_transform + feature_transform after masks are selected.

Order (inside get_dataset, after select_split):
  1. edge_transform: e.g. to_undirected
  2. feature_transform: row_normalize | standardize_per_split
  3. y dtype cast (long for CE, float for BCE)

Standardize_per_split fits μ, σ on the CURRENT split's train mask, so the
result depends on (split_idx, seed). This matches Platonov 2023 protocol.
"""
from __future__ import annotations

import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from .spec import DatasetSpec


def _apply_edge_transform(data: Data, spec: DatasetSpec) -> Data:
    if spec.edge_transform == "none":
        return data
    if spec.edge_transform == "to_undirected":
        data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
        return data
    raise ValueError(f"{spec.name}: unknown edge_transform {spec.edge_transform!r}")


def _apply_feature_transform(data: Data, spec: DatasetSpec) -> Data:
    if spec.feature_transform == "none":
        return data
    if data.x is None:
        raise RuntimeError(f"{spec.name}: feature_transform requested but data.x is None")
    x = data.x.float()
    if spec.feature_transform == "row_normalize":
        # L1 row-normalize: x_ij /= sum_j |x_ij|. Standard Planetoid recipe.
        row_sum = x.abs().sum(dim=1, keepdim=True).clamp_min(1.0)
        data.x = x / row_sum
        return data
    if spec.feature_transform == "standardize_per_split":
        train_mask = data.train_mask
        if train_mask.sum() == 0:
            raise RuntimeError(f"{spec.name}: train mask is empty; cannot standardize")
        mu = x[train_mask].mean(dim=0, keepdim=True)
        sigma = x[train_mask].std(dim=0, keepdim=True).clamp_min(1e-8)
        data.x = (x - mu) / sigma
        return data
    raise ValueError(f"{spec.name}: unknown feature_transform {spec.feature_transform!r}")


def _cast_y(data: Data, spec: DatasetSpec) -> Data:
    if data.y is None:
        return data
    if spec.loss_kind == "cross_entropy":
        data.y = data.y.long()
    elif spec.loss_kind == "bce_logits":
        data.y = data.y.float()
    else:
        raise ValueError(f"{spec.name}: unknown loss_kind {spec.loss_kind!r}")
    return data


def apply_transforms(data: Data, spec: DatasetSpec) -> Data:
    """Apply edge_transform → feature_transform → y dtype cast in order.

    `data` is assumed to already have 1-D bool masks from select_split.
    Returns the same (mutated) Data object — caller clones as needed.
    """
    data = _apply_edge_transform(data, spec)
    data = _apply_feature_transform(data, spec)
    data = _cast_y(data, spec)
    return data
