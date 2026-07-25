"""Sequential Phase-A Simple-HGN sweep over all HGB datasets (shared driver).

Example:
    python -m shgn.sweep_all --device cuda
"""
from __future__ import annotations

from gnn_bench.hetero.sweep import sweep_all_main


def main() -> int:
    return sweep_all_main(
        model_tag="shgn",
        sweep_module="shgn.sweep_optuna",
        exclude=["freebase"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
