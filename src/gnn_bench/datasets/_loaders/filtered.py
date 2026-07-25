"""Custom loader for Platonov 2023 *filtered* chameleon/squirrel datasets.

Source: https://github.com/yandex-research/heterophilous-graphs

The filtered npz files are NOT distributed by PyG. We wrap them in a tiny
InMemoryDataset that downloads on first use.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset, download_url

from ..spec import DatasetSpec


_NAMES = {"chameleon_filtered": "chameleon", "squirrel_filtered": "squirrel"}
_URL_TMPL = (
    "https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/"
    "main/data/{stem}_filtered.npz"
)


class PlatonovFilteredDataset(InMemoryDataset):
    """One-graph InMemoryDataset wrapping a Platonov filtered .npz file.

    Expected npz keys: node_features (N, F), node_labels (N,),
    edges (E, 2), train_masks/val_masks/test_masks (K, N) bool.
    """

    def __init__(self, root: str, stem: str):
        self._stem = stem  # 'chameleon' or 'squirrel'
        super().__init__(root)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> list[str]:
        return [f"{self._stem}_filtered.npz"]

    @property
    def processed_file_names(self) -> list[str]:
        return [f"{self._stem}_filtered.pt"]

    def download(self) -> None:
        download_url(_URL_TMPL.format(stem=self._stem), self.raw_dir)

    def process(self) -> None:
        npz_path = Path(self.raw_dir) / f"{self._stem}_filtered.npz"
        d = np.load(npz_path)
        x = torch.from_numpy(d["node_features"]).float()
        # Raw features — match Platonov 2023 reference code (no normalization).
        # NOTE: the other 5 Heterophilous-Graphs .npz files ship pre-standardized;
        # chameleon/squirrel ship raw Wikipedia page-count features (max ~1e8,
        # heavy-tailed). We tried per-feature z-score (commit history) and it
        # produced no accuracy improvement (~0.3-1.7pp swings within noise)
        # because the heavy-tail max ~30-47sigma still dominates. Sticking with
        # raw matches the paper's protocol; expect large val_loss magnitudes
        # which do NOT affect argmax-based model selection.
        y = torch.from_numpy(d["node_labels"]).long()
        # edges stored as (E, 2); PyG wants (2, E).
        edge_index = torch.from_numpy(d["edges"]).long().t().contiguous()
        # masks stored as (K, N); transpose to (N, K) so split selection
        # can pick a column like every other predefined-split dataset.
        train_mask = torch.from_numpy(d["train_masks"]).bool().t().contiguous()
        val_mask = torch.from_numpy(d["val_masks"]).bool().t().contiguous()
        test_mask = torch.from_numpy(d["test_masks"]).bool().t().contiguous()
        data = Data(
            x=x, y=y, edge_index=edge_index,
            train_mask=train_mask, val_mask=val_mask, test_mask=test_mask,
        )
        self.save([data], self.processed_paths[0])


def load_filtered(spec: DatasetSpec, root: str) -> Data:
    if spec.name not in _NAMES:
        raise ValueError(f"load_filtered: unsupported {spec.name!r}")
    ds = PlatonovFilteredDataset(
        root=str(Path(root) / "PlatonovFiltered" / spec.name),
        stem=_NAMES[spec.name],
    )
    return ds[0]
