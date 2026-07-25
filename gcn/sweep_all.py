"""Sequential Phase-A GCN sweep over all homogeneous datasets (shared driver).

Example:
    python -m gcn.sweep_all --device cuda
"""
from __future__ import annotations

from gnn_bench.homo.sweep import HOMO_DATASETS, sweep_all_main

# Re-export for any external importers / parity tests.
DATASETS = list(HOMO_DATASETS)


def main() -> int:
    return sweep_all_main(
        model_tag="gcn",
        sweep_module="gcn.sweep_optuna",
    )


if __name__ == "__main__":
    raise SystemExit(main())
