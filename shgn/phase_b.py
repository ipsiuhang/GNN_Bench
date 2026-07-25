"""Phase-B re-evaluation CLI for Simple-HGN (delegates to shared hetero driver).

Selects top configs by LOWEST validation loss, reports micro/macro-F1.
Example:
    python -m shgn.phase_b --dataset dblp --device cuda
"""
from __future__ import annotations

from gnn_bench.hetero.sweep import phase_b_main

from .train import HParams, run_one


def main() -> int:
    return phase_b_main(
        model_tag="shgn",
        run_one=run_one,
        hparams_cls=HParams,
    )


if __name__ == "__main__":
    raise SystemExit(main())
