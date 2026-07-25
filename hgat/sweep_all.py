"""Sequential Phase-A HGAT sweep over all HGB datasets (delegates to shared).

Example:
    python -m hgat.sweep_all --device cuda
"""
from __future__ import annotations

from gnn_bench.hetero.sweep import sweep_all_main


def main() -> int:
    return sweep_all_main(
        model_tag="hgat",
        sweep_module="hgat.sweep_optuna",
        exclude=["freebase"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
