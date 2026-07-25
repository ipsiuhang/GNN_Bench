"""Frozen container returned by get_dataset()."""
from __future__ import annotations

from dataclasses import dataclass

from torch_geometric.data import Data, HeteroData

from .spec import DatasetSpec


@dataclass(frozen=True)
class PreparedDataset:
    data: Data | HeteroData
    spec: DatasetSpec
    split_idx: int
    seed: int
