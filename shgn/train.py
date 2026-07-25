"""Single-run Simple-HGN training: one (dataset, split_idx, model_seed,
hparams) combination -> one result dict.

Public entry point:
    run_one(name, split_idx, model_seed, hparams, *, data_root, device) -> dict
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from dataclasses import dataclass
from typing import Any

import torch

from gnn_bench.hetero import load_hetero_context, run_hetero_training, set_seed

from .model import SHGN


@dataclass(frozen=True)
class HParams:
    num_layers: int
    hidden_dim: int
    heads: int
    edge_emb_dim: int
    beta: float
    dropout: float
    lr: float
    weight_decay: float = 5e-4
    negative_slope: float = 0.05
    max_epochs: int = 300
    patience: int = 30

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HParams":
        fields = {"num_layers", "hidden_dim", "heads", "edge_emb_dim", "beta",
                  "dropout", "lr", "weight_decay", "negative_slope",
                  "max_epochs", "patience"}
        unknown = set(d) - fields
        if unknown:
            raise ValueError(f"Unknown HParams keys: {sorted(unknown)}")
        return cls(**{k: d[k] for k in fields if k in d})

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers, "hidden_dim": self.hidden_dim,
            "heads": self.heads, "edge_emb_dim": self.edge_emb_dim,
            "beta": self.beta, "dropout": self.dropout, "lr": self.lr,
            "weight_decay": self.weight_decay,
            "negative_slope": self.negative_slope,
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
    """Train one Simple-HGN on (name, split_idx) with ``model_seed`` and return
    a JSON-serialisable result dict."""
    hp = hparams if isinstance(hparams, HParams) else HParams.from_dict(hparams)
    device = torch.device(device)

    ctx = load_hetero_context(name, data_root, split_idx, device)
    num_edge_types = int(ctx.edge_type.max().item()) + 1

    set_seed(model_seed)
    model = SHGN(
        ctx.view.in_dims,
        ctx.view.featureless,
        num_edge_types=num_edge_types,
        hidden_dim=hp.hidden_dim,
        out_dim=ctx.spec.out_dim,
        num_layers=hp.num_layers,
        heads=hp.heads,
        edge_emb_dim=hp.edge_emb_dim,
        beta=hp.beta,
        dropout=hp.dropout,
        negative_slope=hp.negative_slope,
        # Disable the paper's Eq.15 unit-norm on the OUTPUT logits for node
        # classification: normalising logits to unit length caps cross-entropy
        # at a per-class floor (e.g. ~0.55 for 3 classes), making val-loss
        # non-comparable to the unnormalised hgcn/hgat/rgcn baselines and
        # degrading F1. Eq.15 is intended for the link-prediction embedding.
        l2_norm=False,
    ).to(device)

    def forward_fn() -> torch.Tensor:
        return model(ctx.features_list, ctx.edge_index, ctx.edge_type)

    res = run_hetero_training(
        model=model,
        forward_fn=forward_fn,
        y=ctx.y,
        train_mask=ctx.train_mask,
        val_mask=ctx.val_mask,
        test_mask=ctx.test_mask,
        spec=ctx.spec,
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
        "metric": ctx.spec.metric,
        "device": str(device),
        "num_params": int(sum(p.numel() for p in model.parameters())),
    })
    return res


def _cli() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Single Simple-HGN training run.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split-idx", type=int, default=0)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--edge-emb-dim", type=int, default=64)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--negative-slope", type=float, default=0.05)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    hp = HParams(
        num_layers=args.num_layers, hidden_dim=args.hidden_dim,
        heads=args.heads, edge_emb_dim=args.edge_emb_dim, beta=args.beta,
        dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
        negative_slope=args.negative_slope,
        max_epochs=args.max_epochs, patience=args.patience,
    )
    result = run_one(
        args.name, args.split_idx, args.model_seed, hp,
        data_root=args.data_root, device=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _cli()
