"""Sequential Phase-A HAN sweep over the HGB datasets (shared driver).

Example:
    python -m han.sweep_all --device cuda

Freebase is excluded: HAN's metapath graphs (~140M edges) OOM the GPU and are
prohibitively slow on CPU, so HAN does not support Freebase at all. Use
hgcn / hgat / rgcn / shgn for Freebase instead.
"""
from __future__ import annotations

from gnn_bench.hetero.sweep import sweep_all_main


def main() -> int:
    return sweep_all_main(
        model_tag="han",
        sweep_module="han.sweep_optuna",
        exclude=["freebase"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
