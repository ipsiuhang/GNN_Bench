"""Phase-A Optuna sweep CLI for GraphSAGE (delegates to the shared homo driver).

Example:
    python -m sage.sweep_optuna --dataset cora --device cuda
"""
from __future__ import annotations

from gnn_bench.homo.sweep import phase_a_main

from .search_space import sage_space
from .train import HParams, run_one


def main() -> int:
    return phase_a_main(
        model_tag="sage",
        space=sage_space(),
        run_one=run_one,
        hparams_cls=HParams,
    )


if __name__ == "__main__":
    raise SystemExit(main())
