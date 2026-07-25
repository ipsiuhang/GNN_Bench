"""Phase-B re-evaluation CLI for HGCN (delegates to the shared hetero driver).

Selects top configs by LOWEST validation loss, reports micro/macro-F1.
Example:
    python -m hgcn.phase_b --dataset dblp --device cuda
"""
from __future__ import annotations

from gnn_bench.hetero.sweep import phase_b_main

from .train import HParams, run_one


def main() -> int:
    return phase_b_main(
        model_tag="hgcn",
        run_one=run_one,
        hparams_cls=HParams,
    )


if __name__ == "__main__":
    raise SystemExit(main())
