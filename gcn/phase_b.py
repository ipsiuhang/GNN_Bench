"""Phase-B re-evaluation CLI for GCN (delegates to the shared homo driver).

Example:
    python -m gcn.phase_b --dataset cora --device cuda
"""
from __future__ import annotations

from gnn_bench.homo.sweep import phase_b_main

from .train import HParams, run_one


def main() -> int:
    return phase_b_main(
        model_tag="gcn",
        run_one=run_one,
        hparams_cls=HParams,
    )


if __name__ == "__main__":
    raise SystemExit(main())
