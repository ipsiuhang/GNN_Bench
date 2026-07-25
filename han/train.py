"""Single-run HAN training: one (dataset, split_idx, model_seed, hparams)
combination -> one result dict.

Public entry point:
    run_one(name, split_idx, model_seed, hparams, *, data_root, device) -> dict

Unlike the homo-view models, HAN is target-native: it operates directly on the
target nodes via one metapath graph per metapath (see ``han.metapaths``). The
metapath ``edge_index`` tensors are built once on CPU and moved to device.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from dataclasses import dataclass
from typing import Any

import torch

from gnn_bench.datasets.loader import get_dataset
from gnn_bench.hetero import run_hetero_training, set_seed

from .metapaths import build_metapath_edge_index, get_metapaths
from .model import HAN


@dataclass(frozen=True)
class HParams:
    num_layers: int
    hidden_dim: int
    heads: int
    dropout: float
    lr: float
    weight_decay: float = 1e-3
    semantic_hidden: int = 128
    max_epochs: int = 300
    patience: int = 30

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HParams":
        fields = {"num_layers", "hidden_dim", "heads", "dropout", "lr",
                  "weight_decay", "semantic_hidden", "max_epochs", "patience"}
        unknown = set(d) - fields
        if unknown:
            raise ValueError(f"Unknown HParams keys: {sorted(unknown)}")
        return cls(**{k: d[k] for k in fields if k in d})

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers, "hidden_dim": self.hidden_dim,
            "heads": self.heads, "dropout": self.dropout, "lr": self.lr,
            "weight_decay": self.weight_decay,
            "semantic_hidden": self.semantic_hidden,
            "max_epochs": self.max_epochs, "patience": self.patience,
        }


def run_one(
    name: str,
    split_idx: int,
    model_seed: int,
    hparams: HParams | dict[str, Any],
    *,
    data_root: str,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Train one HAN on (name, split_idx) with ``model_seed`` and return a
    JSON-serialisable result dict."""
    hp = hparams if isinstance(hparams, HParams) else HParams.from_dict(hparams)
    device = torch.device(device)

    # Freebase's metapath graphs total ~140M edges (BBB alone ~49M); HAN's
    # per-metapath GAT attention OOMs a 24 GB GPU and is prohibitively slow on
    # CPU (~70 s/epoch, 63 GB RAM). We deliberately do NOT support HAN on
    # Freebase — the other four HGB models cover it via the homogeneous view.
    if name.lower() == "freebase":
        raise ValueError(
            "HAN does not support the 'freebase' dataset: its metapath graphs "
            "(~140M edges) OOM the GPU and are far too slow on CPU. Use hgcn / "
            "hgat / rgcn / shgn for Freebase instead."
        )

    prepared = get_dataset(name, root=data_root, split_idx=split_idx,
                           seed=split_idx)
    spec = prepared.spec
    data = prepared.data
    tt = spec.target_type
    store = data[tt]

    # Metapath graphs (built once on CPU, then moved to device).
    metapaths = get_metapaths(name)
    metapath_edge_indices = [
        build_metapath_edge_index(data, tt, mp).to(device) for mp in metapaths
    ]

    n_target = store.num_nodes
    featureless = "x" not in store or store.x is None
    if featureless:
        target_in_dim = n_target
        target_features = torch.empty(0, device=device)  # ignored (embedding)
    else:
        target_in_dim = int(store.x.shape[1])
        target_features = store.x.to(device)

    y = store.y.to(device)
    train_mask = store.train_mask.to(device)
    val_mask = store.val_mask.to(device)
    test_mask = store.test_mask.to(device)

    set_seed(model_seed)
    model = HAN(
        target_in_dim=target_in_dim,
        target_featureless=featureless,
        num_metapaths=len(metapaths),
        hidden_dim=hp.hidden_dim,
        out_dim=spec.out_dim,
        num_layers=hp.num_layers,
        heads=hp.heads,
        dropout=hp.dropout,
        semantic_hidden=hp.semantic_hidden,
    ).to(device)

    def forward_fn() -> torch.Tensor:
        return model(target_features, metapath_edge_indices)

    res = run_hetero_training(
        model=model,
        forward_fn=forward_fn,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        spec=spec,
        lr=hp.lr,
        weight_decay=hp.weight_decay,
        max_epochs=hp.max_epochs,
        patience=hp.patience,
    )
    res.update({
        "dataset": name,
        "split_idx": int(split_idx),
        "model_seed": int(model_seed),
        "hparams": hp.to_dict(),
        "metric": spec.metric,
        "device": str(device),
        "num_params": int(sum(p.numel() for p in model.parameters())),
        "num_metapaths": len(metapaths),
    })
    return res


def _cli() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Single HAN training run.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split-idx", type=int, default=0)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--hidden-dim", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.6)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--semantic-hidden", type=int, default=128)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    hp = HParams(
        num_layers=args.num_layers, hidden_dim=args.hidden_dim,
        heads=args.heads, dropout=args.dropout, lr=args.lr,
        weight_decay=args.weight_decay, semantic_hidden=args.semantic_hidden,
        max_epochs=args.max_epochs, patience=args.patience,
    )
    result = run_one(
        args.name, args.split_idx, args.model_seed, hp,
        data_root=args.data_root, device=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _cli()
