"""Replicate HGB paper Simple-HGN hyperparameters under GNN_Bench.

Paper Appendix C.1.1 defaults (Lv et al. 2021):
  hidden=64, heads=8, edge_emb=64, beta=0.05, dropout=0.5,
  lr=5e-4, negative_slope=0.05 (IMDB: 0.1)
  layers: DBLP/ACM=3, IMDB=6
  weight_decay: DBLP/ACM=5e-3, IMDB=1e-3
  feats_type (HGB): DBLP=3 (all one-hot), ACM=2 (target real), IMDB=0 (all real)

Runs each config with 5 seeds (paper uses 5 runs) at full 300/30 budget.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gnn_bench.datasets._loaders import to_homogeneous  # noqa: E402
from gnn_bench.datasets.loader import get_dataset  # noqa: E402
from gnn_bench.hetero import run_hetero_training, set_seed  # noqa: E402
from shgn.model import SHGN  # noqa: E402
from shgn.train import HParams  # noqa: E402

PAPER = {
    "dblp": {
        "feats_scheme": "all_onehot",  # HGB feats_type 3
        "hp": dict(
            num_layers=3, hidden_dim=64, heads=8, edge_emb_dim=64,
            beta=0.05, dropout=0.5, lr=5e-4, weight_decay=5e-3,
            negative_slope=0.05, max_epochs=300, patience=30,
        ),
    },
    "acm": {
        "feats_scheme": "target_onehot",  # HGB feats_type 2
        "hp": dict(
            num_layers=3, hidden_dim=64, heads=8, edge_emb_dim=64,
            beta=0.05, dropout=0.5, lr=5e-4, weight_decay=5e-3,
            negative_slope=0.05, max_epochs=300, patience=30,
        ),
    },
    "imdb": {
        "feats_scheme": "real_or_onehot",  # HGB feats_type 0 (all real where present)
        "hp": dict(
            num_layers=6, hidden_dim=64, heads=8, edge_emb_dim=64,
            beta=0.05, dropout=0.5, lr=5e-4, weight_decay=1e-3,
            negative_slope=0.1, max_epochs=300, patience=30,
        ),
    },
}

PAPER_SCORES = {
    "dblp": (96.03, 95.83),
    "acm": (93.61, 93.65),
    "imdb": (67.86, 59.83),
}


def _run_once(
    name: str,
    feats_scheme: str,
    hp: HParams,
    *,
    model_seed: int,
    data_root: str,
    device: torch.device,
    l2_norm: bool,
) -> dict:
    prepared = get_dataset(name, root=data_root, split_idx=0, seed=0)
    spec = prepared.spec
    view = to_homogeneous(prepared.data, spec.target_type, feats_scheme=feats_scheme)
    features_list = [f.to(device) for f in view.features_list]
    edge_index = view.edge_index.to(device)
    edge_type = view.edge_type.to(device)
    y = view.y.to(device)
    train_mask = view.train_mask.to(device)
    val_mask = view.val_mask.to(device)
    test_mask = view.test_mask.to(device)
    num_edge_types = int(edge_type.max().item()) + 1

    set_seed(model_seed)
    model = SHGN(
        view.in_dims,
        view.featureless,
        num_edge_types=num_edge_types,
        hidden_dim=hp.hidden_dim,
        out_dim=spec.out_dim,
        num_layers=hp.num_layers,
        heads=hp.heads,
        edge_emb_dim=hp.edge_emb_dim,
        beta=hp.beta,
        dropout=hp.dropout,
        negative_slope=hp.negative_slope,
        l2_norm=l2_norm,
    ).to(device)

    def forward_fn():
        return model(features_list, edge_index, edge_type)

    return run_hetero_training(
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["dblp", "acm", "imdb", "all"], default="all")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--l2-norm", action="store_true", help="Enable Eq.15 L2 norm (paper default)")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    names = ["dblp", "acm", "imdb"] if args.dataset == "all" else [args.dataset]

    for name in names:
        cfg = PAPER[name]
        hp = HParams.from_dict(cfg["hp"])
        micros, macros = [], []
        print(f"\n=== {name.upper()} paper HP (feats={cfg['feats_scheme']}, "
              f"l2_norm={args.l2_norm}) ===")
        for s in range(args.seeds):
            res = _run_once(
                name, cfg["feats_scheme"], hp,
                model_seed=s, data_root=args.data_root, device=device,
                l2_norm=args.l2_norm,
            )
            mi = res["test_at_best_val"] * 100
            ma = res["test_macro"] * 100
            micros.append(mi)
            macros.append(ma)
            print(f"  seed {s}: micro={mi:.2f}% macro={ma:.2f}% "
                  f"(epoch {res['epoch_at_best_val']}, {res['status']})")

        pm, pM = PAPER_SCORES[name]
        print(
            f"  mean±std: micro={statistics.mean(micros):.2f}±"
            f"{statistics.pstdev(micros):.2f}%  macro={statistics.mean(macros):.2f}±"
            f"{statistics.pstdev(macros):.2f}%"
        )
        print(
            f"  paper:    micro={pm:.2f}% macro={pM:.2f}%  "
            f"delta: {statistics.mean(micros)-pm:+.2f} / "
            f"{statistics.mean(macros)-pM:+.2f} pp"
        )


if __name__ == "__main__":
    main()