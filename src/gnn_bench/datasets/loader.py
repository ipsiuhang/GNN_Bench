"""Public entry point: get_dataset(name, root, *, split_idx, seed) -> PreparedDataset.

Pipeline:
  1. Lookup spec in registry
  2. Load raw Data via family-specific loader
  3. select_split(spec, split_idx, seed)  → 1-D bool masks
  4. apply_transforms(spec)               → edge + feature + y dtype
  5. Wrap in frozen PreparedDataset
"""
from __future__ import annotations

from ._loaders import load_filtered, load_heterophilic, load_homophilic, load_hgb
from ._split import select_split
from ._transforms import apply_transforms
from .prepared import PreparedDataset
from .registry import get_spec
from .spec import DatasetSpec


_HOMO_FAMILIES = {"planetoid", "amazon", "coauthor"}
_HETERO_FAMILIES = {"webkb", "actor", "heterophilous"}
_FILTERED_FAMILIES = {"platonov_filtered"}
_HGB_FAMILIES = {"hgb"}


def _load_raw(spec: DatasetSpec, root: str):
    if spec.family in _HOMO_FAMILIES:
        return load_homophilic(spec, root)
    if spec.family in _HETERO_FAMILIES:
        return load_heterophilic(spec, root)
    if spec.family in _FILTERED_FAMILIES:
        return load_filtered(spec, root)
    raise ValueError(f"{spec.name}: unsupported family {spec.family!r}")


def get_dataset(
    name: str,
    root: str,
    *,
    split_idx: int = 0,
    seed: int = 0,
) -> PreparedDataset:
    """Load a benchmark dataset, ready for training.

    Args:
        name: canonical lowercase name (e.g. ``"cora"``, ``"roman_empire"``).
        root: directory under which per-family caches live.
        split_idx: which split to materialise (0..num_splits-1).
        seed: only used by ``random_shchur`` policy.
    """
    spec = get_spec(name)
    if split_idx < 0 or split_idx >= spec.num_splits:
        raise IndexError(
            f"{name}: split_idx={split_idx} out of range [0, {spec.num_splits})"
        )
    if spec.family in _HGB_FAMILIES:
        # Heterogeneous path: PyG HGBDataset already provides real author
        # train/test labels (verified). We carve val from train per seed and
        # store the HeteroData directly — homogeneous select_split /
        # apply_transforms do not apply.
        data = load_hgb(spec, root, seed=seed)
        return PreparedDataset(data=data, spec=spec, split_idx=split_idx, seed=seed)
    raw = _load_raw(spec, root)
    data = select_split(raw, spec, split_idx, seed)
    data = apply_transforms(data, spec)
    return PreparedDataset(data=data, spec=spec, split_idx=split_idx, seed=seed)
