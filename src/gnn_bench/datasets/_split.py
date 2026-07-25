"""select_split: dispatch by spec.split_policy → produce 1-D bool masks.

Always operates on a freshly cloned Data so caller mutations don't leak.
"""
from __future__ import annotations

import hashlib

import torch
from torch_geometric.data import Data

from .spec import DatasetSpec


def _stable_seed64(spec_name: str, split_idx: int, seed: int) -> int:
    """Deterministic 64-bit seed from (spec_name, split_idx, seed).

    Uses blake2s so the value is stable across processes / PYTHONHASHSEED
    settings — unlike Python's built-in hash() which is salted per process.
    """
    payload = f"{spec_name}|{int(split_idx)}|{int(seed)}".encode("utf-8")
    digest = hashlib.blake2s(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)


def _check_1d_bool(data: Data, name: str) -> None:
    for mname in ("train_mask", "val_mask", "test_mask"):
        m = getattr(data, mname, None)
        if m is None:
            raise RuntimeError(f"{name}: missing {mname}")
        if m.dtype != torch.bool:
            raise RuntimeError(
                f"{name}: {mname}.dtype={m.dtype}, expected torch.bool"
            )
        if m.dim() != 1:
            raise RuntimeError(
                f"{name}: {mname}.shape={tuple(m.shape)}, expected 1-D"
            )


def _slice_predefined(mask: torch.Tensor, split_idx: int, name: str) -> torch.Tensor:
    """Slice column `split_idx` from an [N, K] predefined mask tensor.

    If mask is already 1-D, return as-is.
    """
    if mask.dim() == 1:
        return mask.to(torch.bool)
    if mask.dim() != 2:
        raise RuntimeError(f"{name}: unexpected mask.shape={tuple(mask.shape)}")
    if split_idx < 0 or split_idx >= mask.shape[1]:
        raise IndexError(
            f"{name}: split_idx={split_idx} out of range for "
            f"num_splits={mask.shape[1]}"
        )
    return mask[:, split_idx].to(torch.bool)


def _random_shchur_split(
    y: torch.Tensor,
    num_classes: int,
    train_per_class: int,
    val_per_class: int,
    *,
    spec_name: str,
    split_idx: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a Shchur 2018 random split: train_per_class + val_per_class
    per class, rest as test. Deterministic from (spec_name, split_idx, seed)
    via a local torch.Generator (pure-torch, no numpy global state).
    """
    n = y.shape[0]
    # Local generator, seeded deterministically (blake2s — not PYTHONHASHSEED-salted).
    seed64 = _stable_seed64(spec_name, split_idx, seed)
    g = torch.Generator()
    # torch.Generator.manual_seed requires int in [-2^63, 2^63-1].
    g.manual_seed(seed64 & 0x7FFF_FFFF_FFFF_FFFF)

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)

    for c in range(num_classes):
        idx_c = (y == c).nonzero(as_tuple=False).flatten()
        if idx_c.numel() < train_per_class + val_per_class:
            raise RuntimeError(
                f"{spec_name}: class {c} has only {idx_c.numel()} nodes; "
                f"need >= {train_per_class + val_per_class}"
            )
        perm = idx_c[torch.randperm(idx_c.numel(), generator=g)]
        train_mask[perm[:train_per_class]] = True
        val_mask[perm[train_per_class:train_per_class + val_per_class]] = True
        test_mask[perm[train_per_class + val_per_class:]] = True

    return train_mask, val_mask, test_mask


def select_split(
    data: Data, spec: DatasetSpec, split_idx: int, seed: int
) -> Data:
    """Produce a fresh Data clone with 1-D bool train/val/test masks per
    `spec.split_policy`. Does NOT apply edge/feature transforms — that's
    `_transforms.apply_transforms`.
    """
    data = data.clone()
    policy = spec.split_policy

    if policy == "fixed":
        # Planetoid: masks already 1-D and bool.
        _check_1d_bool(data, spec.name)
        return data

    if policy == "predefined_10":
        data.train_mask = _slice_predefined(data.train_mask, split_idx, spec.name)
        data.val_mask = _slice_predefined(data.val_mask, split_idx, spec.name)
        data.test_mask = _slice_predefined(data.test_mask, split_idx, spec.name)
        _check_1d_bool(data, spec.name)
        return data

    if policy == "random_shchur":
        if spec.train_per_class is None or spec.val_per_class is None:
            raise RuntimeError(
                f"{spec.name}: random_shchur requires train_per_class & val_per_class"
            )
        tr, va, te = _random_shchur_split(
            data.y, spec.num_classes,
            spec.train_per_class, spec.val_per_class,
            spec_name=spec.name, split_idx=split_idx, seed=seed,
        )
        data.train_mask = tr
        data.val_mask = va
        data.test_mask = te
        return data

    raise ValueError(f"{spec.name}: unknown split_policy {policy!r}")
