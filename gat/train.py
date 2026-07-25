"""Single-run GAT training: parallel to ``gcn.train``.

Only deltas from the GCN trainer:
  * Imports ``GAT`` instead of ``GCN``.
  * ``HParams`` adds a required ``heads`` field.
  * Model construction passes ``heads=hp.heads``.

Training loop lives in ``gnn_bench.homo.train``.
"""
from __future__ import annotations

import os
# Set BEFORE torch import so cuBLAS picks it up at first init (audit fix).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from dataclasses import dataclass
from typing import Any

import torch

from gnn_bench.datasets.loader import get_dataset
from gnn_bench.homo import maybe_cap_cuda_memory, run_homo_training, set_seed

# Re-export for callers that historically imported set_seed from this module.
__all__ = ["HParams", "run_one", "set_seed"]

from .model import GAT


@dataclass(frozen=True)
class HParams:
    num_layers: int
    hidden_dim: int
    heads: int
    dropout: float
    lr: float
    weight_decay: float = 5e-4
    max_epochs: int = 1000
    patience: int = 100

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "HParams":
        fields = {"num_layers", "hidden_dim", "heads", "dropout", "lr",
                  "weight_decay", "max_epochs", "patience"}
        unknown = set(d) - fields
        if unknown:
            raise ValueError(f"Unknown HParams keys: {sorted(unknown)}")
        return cls(**{k: d[k] for k in fields if k in d})

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers, "hidden_dim": self.hidden_dim,
            "heads": self.heads,
            "dropout": self.dropout, "lr": self.lr,
            "weight_decay": self.weight_decay,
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
    """Train one GAT on (dataset=name, split_idx) with `model_seed` and
    return a JSON-serialisable result dict.

    See ``gcn.train.run_one`` for the determinism contract and status
    semantics; both are intentionally identical between GCN and GAT.
    """
    hp = hparams if isinstance(hparams, HParams) else HParams.from_dict(hparams)
    device = torch.device(device)

    maybe_cap_cuda_memory(device)

    prepared = get_dataset(name, root=data_root, split_idx=split_idx, seed=split_idx)
    data = prepared.data.to(device)
    spec = prepared.spec

    set_seed(model_seed)
    model = GAT(
        in_dim=int(data.x.shape[1]),
        hidden_dim=hp.hidden_dim,
        out_dim=spec.out_dim,
        num_layers=hp.num_layers,
        heads=hp.heads,
        dropout=hp.dropout,
    ).to(device)

    def forward_fn() -> torch.Tensor:
        return model(data.x, data.edge_index)

    res = run_homo_training(
        model=model,
        forward_fn=forward_fn,
        y=data.y,
        train_mask=data.train_mask,
        val_mask=data.val_mask,
        test_mask=data.test_mask,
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
    })
    return res


def _cli() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Single GAT training run.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split-idx", type=int, default=0)
    ap.add_argument("--model-seed", type=int, default=0)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--max-epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    hp = HParams(
        num_layers=args.num_layers, hidden_dim=args.hidden_dim,
        heads=args.heads,
        dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
        max_epochs=args.max_epochs, patience=args.patience,
    )
    result = run_one(
        args.name, args.split_idx, args.model_seed, hp,
        data_root=args.data_root, device=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _cli()
