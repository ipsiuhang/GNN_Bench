"""Loaders for heterophilic datasets shipped with PyG."""
from __future__ import annotations

from pathlib import Path

from torch_geometric.data import Data
from torch_geometric.datasets import (
    Actor,
    HeterophilousGraphDataset,
    WebKB,
)

from ..spec import DatasetSpec


_WEBKB = {"texas": "Texas", "wisconsin": "Wisconsin", "cornell": "Cornell"}
_HETERO = {
    "roman_empire": "Roman-empire",
    "amazon_ratings": "Amazon-ratings",
    "questions": "Questions",
    "minesweeper": "Minesweeper",
    "tolokers": "Tolokers",
}


def load_heterophilic(spec: DatasetSpec, root: str) -> Data:
    root_p = Path(root)
    family, name = spec.family, spec.name

    if family == "webkb":
        ds = WebKB(root=str(root_p / "WebKB"), name=_WEBKB[name])
        return ds[0]

    if family == "actor":
        # PyG's Actor puts files directly under root/ — give it its own dir.
        ds = Actor(root=str(root_p / "Actor"))
        return ds[0]

    if family == "heterophilous":
        ds = HeterophilousGraphDataset(
            root=str(root_p / "Heterophilous"),
            name=_HETERO[name],
        )
        return ds[0]

    raise ValueError(f"load_heterophilic: unsupported family {family!r}")
