"""Loader for heterogeneous HGB node-classification datasets.

Covers DBLP / ACM / IMDB / Freebase from PyG's ``HGBDataset``. Unlike the
homogeneous families, these are multi-node-type graphs, so the registration is
deliberately MODEL-INDEPENDENT:

  * We keep the raw PyG ``HeteroData`` (real per-type features + all edge types
    + author train/test masks on the target type) as the stored object.
  * A separate ``to_homogeneous`` helper produces the HGB-style homogeneous
    view (per-type feature list + merged adjacency + node/edge-type vectors)
    that simple GCN/GAT baselines consume via a per-type input projection.

Empirically verified (tools/verify_hgb_labels.py, 2026-06-10): PyG's processed
test labels are the REAL author labels for all 4 datasets (the "randomized"
docstring is stale), so we use PyG's train/test masks + ``y`` directly and only
carve a validation set out of the labeled train nodes.
"""
from __future__ import annotations

import builtins
import functools
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch_geometric.data import HeteroData
from torch_geometric.datasets import HGBDataset

from ..spec import DatasetSpec
from .._split import _stable_seed64

# Explicitly opt out of sparse-tensor invariant checking (we build only trivially
# valid sparse tensors, e.g. identity one-hots). Setting the global flag
# explicitly silences PyTorch's "implicitly disabled" UserWarning without
# changing behaviour (the default is already no-check).
torch.sparse.check_sparse_tensor_invariants.disable()


@contextmanager
def _utf8_open_default():
    """Force text ``open()`` to default to UTF-8 inside the block.

    PyG's ``HGBDataset.process()`` reads the raw HGB ``*.dat`` files with a
    bare ``open(path)``, which uses the OS locale encoding (e.g. cp950 on a
    zh-Windows box) and crashes on the UTF-8 author/term strings. We default
    only the *text* path (no explicit ``encoding`` and not binary) to UTF-8.
    """
    real_open = builtins.open

    @functools.wraps(real_open)
    def _open(file, mode="r", *args, **kwargs):
        if "b" not in mode and kwargs.get("encoding") is None and len(args) < 2:
            kwargs["encoding"] = "utf-8"
        return real_open(file, mode, *args, **kwargs)

    builtins.open = _open
    try:
        yield
    finally:
        builtins.open = real_open


# Canonical lowercase name -> (PyG dataset name, target node type).
_HGB = {
    "dblp": ("DBLP", "author"),
    "acm": ("ACM", "paper"),
    "imdb": ("IMDB", "movie"),
    "freebase": ("Freebase", "book"),
}


def hgb_pyg_name(name: str) -> tuple[str, str]:
    """Return (PyG name, target type) for a canonical hgb dataset name."""
    try:
        return _HGB[name]
    except KeyError as e:
        raise KeyError(
            f"{name!r} is not an HGB dataset. Known: {sorted(_HGB)}"
        ) from e


def load_hgb_hetero(spec: DatasetSpec, root: str) -> HeteroData:
    """Load the raw PyG ``HeteroData`` for an HGB dataset (no split/val carve)."""
    pyg_name, target = hgb_pyg_name(spec.name)
    if spec.target_type is not None and spec.target_type != target:
        raise ValueError(
            f"{spec.name}: spec.target_type={spec.target_type!r} != "
            f"expected {target!r}"
        )
    with _utf8_open_default():
        ds = HGBDataset(root=str(Path(root) / "HGB"), name=pyg_name)
    return ds[0]


def _carve_val(
    train_mask: torch.Tensor, val_fraction: float, seed64: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a 1-D bool train mask into (new_train, val) deterministically.

    ``val_fraction`` of the labeled train nodes become validation. Matches the
    HGB convention of carving val out of the labeled train set (PyG ships only
    train/test masks). Deterministic from ``seed64``.
    """
    train_idx = train_mask.nonzero(as_tuple=False).view(-1)
    g = torch.Generator().manual_seed(seed64 & 0x7FFF_FFFF_FFFF_FFFF)
    perm = train_idx[torch.randperm(train_idx.numel(), generator=g)]
    n_val = int(round(val_fraction * train_idx.numel()))
    new_train = torch.zeros_like(train_mask)
    val = torch.zeros_like(train_mask)
    val[perm[:n_val]] = True
    new_train[perm[n_val:]] = True
    return new_train, val


def load_hgb(spec: DatasetSpec, root: str, *, seed: int) -> HeteroData:
    """Load an HGB dataset, carve a validation set, and cast label dtype.

    Returns a cloned ``HeteroData`` whose target node type has 1-D bool
    ``train_mask`` / ``val_mask`` / ``test_mask`` and a dtype-correct ``y``
    (long for cross-entropy, float for multi-label BCE). Verifies the number
    of classes matches the spec so a silent dataset change can't pass.
    """
    pyg_name, target = hgb_pyg_name(spec.name)
    data = load_hgb_hetero(spec, root).clone()
    store = data[target]

    if not hasattr(store, "train_mask") or not hasattr(store, "test_mask"):
        raise RuntimeError(f"{spec.name}: target {target!r} missing author masks")

    # Carve validation out of the labeled train nodes (deterministic).
    seed64 = _stable_seed64(spec.name, 0, seed)
    new_train, val = _carve_val(store.train_mask, spec.val_fraction, seed64)
    store.train_mask = new_train
    store.val_mask = val

    # Cast label dtype + verify class count.
    y = store.y
    if spec.multi_label:
        if y.dim() != 2:
            raise RuntimeError(f"{spec.name}: multi_label expects y [N, C], got {tuple(y.shape)}")
        n_classes = y.size(1)
        store.y = y.float()
    else:
        if y.dim() != 1:
            raise RuntimeError(f"{spec.name}: expected 1-D y, got {tuple(y.shape)}")
        n_classes = int(y[store.train_mask | store.val_mask | store.test_mask].max().item()) + 1
        store.y = y.long()
    if n_classes != spec.num_classes:
        raise RuntimeError(
            f"{spec.name}: data has {n_classes} classes but spec.num_classes="
            f"{spec.num_classes}"
        )
    return data


# ---------------------------------------------------------------------------
# Homogeneous view (HGB-style) — built on demand from a HeteroData
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HomoView:
    """HGB-style homogeneous view of a heterogeneous graph.

    Node indices are global (types concatenated in ``node_types`` order, each
    block sized by that type's node count). Only target-type nodes carry
    labels and train/val/test membership.
    """
    node_types: list[str]
    edge_types: list[tuple[str, str, str]]
    features_list: list[torch.Tensor]   # one per node type, aligned to node_types
    in_dims: list[int]                  # features_list[i].shape[1]
    featureless: list[bool]             # True where features_list[i] is a one-hot identity
    node_offsets: dict[str, int]
    num_nodes: int
    edge_index: torch.Tensor            # [2, E] global indices
    edge_type: torch.Tensor             # [E] long
    node_type: torch.Tensor             # [N] long
    target_type: str
    target_mask: torch.Tensor           # [N] bool: target-type nodes
    y: torch.Tensor                     # [N] or [N, C], valid only on target_mask
    train_mask: torch.Tensor            # [N] bool
    val_mask: torch.Tensor              # [N] bool
    test_mask: torch.Tensor             # [N] bool


def _sparse_identity(n: int) -> torch.Tensor:
    """Sparse [n, n] identity — one-hot features for a featureless type.

    Kept sparse so featureless types (e.g. all of Freebase, ~180k nodes) cost
    O(n) memory, not O(n^2). A per-type ``nn.Linear`` applied to this is exactly
    a learnable embedding table over those nodes.
    """
    idx = torch.arange(n)
    indices = torch.stack([idx, idx], dim=0)
    values = torch.ones(n)
    return torch.sparse_coo_tensor(indices, values, (n, n)).coalesce()


def to_homogeneous(
    data: HeteroData,
    target_type: str,
    *,
    feats_scheme: str = "real_or_onehot",
) -> HomoView:
    """Build the HGB-style homogeneous view from a ``HeteroData``.

    feats_scheme:
      * ``"real_or_onehot"`` (default): each type uses its real features if it
        has any, else a sparse one-hot identity. This keeps all available
        semantic features and gives featureless types a learnable identity.
      * ``"target_onehot"``: only the target type keeps real features (if any);
        every other type gets a sparse one-hot identity (HGB feats_type 2).
      * ``"all_onehot"``: every type gets a sparse one-hot identity
        (HGB feats_type 3).
    """
    node_types = list(data.node_types)
    edge_types = list(data.edge_types)

    # --- per-type features ---
    features_list: list[torch.Tensor] = []
    featureless: list[bool] = []
    for nt in node_types:
        n = data[nt].num_nodes
        has_x = "x" in data[nt] and data[nt].x is not None
        if feats_scheme == "real_or_onehot":
            use_real = has_x
        elif feats_scheme == "target_onehot":
            use_real = has_x and nt == target_type
        elif feats_scheme == "all_onehot":
            use_real = False
        else:
            raise ValueError(f"unknown feats_scheme {feats_scheme!r}")
        features_list.append(data[nt].x.float() if use_real else _sparse_identity(n))
        featureless.append(not use_real)
    in_dims = [f.shape[1] for f in features_list]

    # --- node offsets / node_type vector ---
    node_offsets: dict[str, int] = {}
    cur = 0
    for nt in node_types:
        node_offsets[nt] = cur
        cur += data[nt].num_nodes
    num_nodes = cur

    node_type = torch.zeros(num_nodes, dtype=torch.long)
    for ti, nt in enumerate(node_types):
        s = node_offsets[nt]
        node_type[s : s + data[nt].num_nodes] = ti

    # --- merged edge_index + edge_type ---
    ei_blocks: list[torch.Tensor] = []
    et_blocks: list[torch.Tensor] = []
    for ei_id, et in enumerate(edge_types):
        src_t, _, dst_t = et
        ei = data[et].edge_index.clone()
        ei[0] += node_offsets[src_t]
        ei[1] += node_offsets[dst_t]
        ei_blocks.append(ei)
        et_blocks.append(torch.full((ei.size(1),), ei_id, dtype=torch.long))
    edge_index = torch.cat(ei_blocks, dim=1)
    edge_type = torch.cat(et_blocks, dim=0)

    # --- target labels + masks projected to global indices ---
    s = node_offsets[target_type]
    n_t = data[target_type].num_nodes
    target_mask = torch.zeros(num_nodes, dtype=torch.bool)
    target_mask[s : s + n_t] = True

    y_local = data[target_type].y
    if y_local.dim() == 1:
        y = torch.zeros(num_nodes, dtype=y_local.dtype)
    else:
        y = torch.zeros(num_nodes, y_local.size(1), dtype=y_local.dtype)
    y[s : s + n_t] = y_local

    def _project(mask_local: torch.Tensor) -> torch.Tensor:
        m = torch.zeros(num_nodes, dtype=torch.bool)
        m[s : s + n_t] = mask_local
        return m

    return HomoView(
        node_types=node_types,
        edge_types=edge_types,
        features_list=features_list,
        in_dims=in_dims,
        featureless=featureless,
        node_offsets=node_offsets,
        num_nodes=num_nodes,
        edge_index=edge_index,
        edge_type=edge_type,
        node_type=node_type,
        target_type=target_type,
        target_mask=target_mask,
        y=y,
        train_mask=_project(data[target_type].train_mask),
        val_mask=_project(data[target_type].val_mask),
        test_mask=_project(data[target_type].test_mask),
    )
