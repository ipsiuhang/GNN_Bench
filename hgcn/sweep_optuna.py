"""Phase-A Optuna sweep CLI for HGCN (delegates to the shared hetero driver).

Optimises validation loss (minimise). Example:
    python -m hgcn.sweep_optuna --dataset dblp --device cuda
"""
from __future__ import annotations

from gnn_bench.hetero.sweep import phase_a_main

from .search_space import hgcn_space
from .train import HParams, run_one


def main() -> int:
    return phase_a_main(
        model_tag="hgcn",
        space=hgcn_space(),
        run_one=run_one,
        hparams_cls=HParams,
    )


if __name__ == "__main__":
    raise SystemExit(main())
