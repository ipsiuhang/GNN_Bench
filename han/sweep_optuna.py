"""Phase-A Optuna sweep CLI for HAN (delegates to the shared hetero driver).

Optimises validation loss (minimise). Example:
    python -m han.sweep_optuna --dataset dblp --device cuda

Note: HAN does not support Freebase (its metapath graphs ~140M edges OOM the
GPU and are too slow on CPU); ``han.train.run_one`` raises for that dataset.
"""
from __future__ import annotations

from gnn_bench.hetero.sweep import phase_a_main

from .search_space import han_space
from .train import HParams, run_one


def main() -> int:
    return phase_a_main(
        model_tag="han",
        space=han_space(),
        run_one=run_one,
        hparams_cls=HParams,
    )


if __name__ == "__main__":
    raise SystemExit(main())
