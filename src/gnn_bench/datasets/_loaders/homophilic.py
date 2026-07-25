"""Loaders for homophilic citation/co-purchase/co-authorship datasets."""
from __future__ import annotations

from pathlib import Path

from torch_geometric.data import Data
from torch_geometric.datasets import Amazon, Coauthor, Planetoid

from ..spec import DatasetSpec


_PLANETOID = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
_AMAZON = {"computers": "Computers", "photo": "Photo"}
_COAUTHOR = {"cs": "CS", "physics": "Physics"}


def load_homophilic(spec: DatasetSpec, root: str) -> Data:
    """Dispatch by spec.family to the matching PyG dataset class.

    Returns the raw `Data` object (pre-split, pre-transform). Each PyG class
    caches into its own subdir under `root` to avoid collisions.
    """
    root_p = Path(root)
    family, name = spec.family, spec.name

    if family == "planetoid":
        ds = Planetoid(root=str(root_p / "Planetoid"), name=_PLANETOID[name])
        return ds[0]

    if family == "amazon":
        ds = Amazon(root=str(root_p / "Amazon"), name=_AMAZON[name])
        return ds[0]

    if family == "coauthor":
        ds = Coauthor(root=str(root_p / "Coauthor"), name=_COAUTHOR[name])
        return ds[0]

    raise ValueError(f"load_homophilic: unsupported family {family!r}")
