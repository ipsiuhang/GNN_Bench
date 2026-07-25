"""Sequential Phase-A HGCN sweep over all HGB datasets (delegates to shared).

Example:
    python -m hgcn.sweep_all --device cuda
"""
from __future__ import annotations

from gnn_bench.hetero.sweep import sweep_all_main


def main() -> int:
    return sweep_all_main(
        model_tag="hgcn",
        sweep_module="hgcn.sweep_optuna",
        exclude=["freebase"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
