"""Phase-A Optuna sweep CLI for GCN (delegates to the shared homo driver).

Example:
    python -m gcn.sweep_optuna --dataset cora --device cuda
"""
from __future__ import annotations

from gnn_bench.homo.sweep import phase_a_main

from .search_space import gcn_space
from .train import HParams, run_one


def main() -> int:
    return phase_a_main(
        model_tag="gcn",
        space=gcn_space(),
        run_one=run_one,
        hparams_cls=HParams,
    )


if __name__ == "__main__":
    raise SystemExit(main())
