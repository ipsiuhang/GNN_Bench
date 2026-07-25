# `gnn_bench.homo`

## Purpose

Shared infrastructure for **homogeneous** node-classification model packages
(`gcn`, `gat`, `sage`). Each package keeps only its architecture, search
space, and a thin `run_one`; this package owns:

1. The val-loss early-stopping train loop
2. Seeding + CUDA memory-fraction cap
3. Phase-A / Phase-B / sweep-all CLI drivers

Heterogeneous HGB models use [`gnn_bench.hetero`](../hetero/README.md)
instead — different objective and Phase-B schema.

## File map

| File | Role |
|---|---|
| [`train.py`](train.py) | `set_seed`, `maybe_cap_cuda_memory`, `run_homo_training` |
| [`sweep.py`](sweep.py) | `phase_a_main`, `phase_b_main`, `sweep_all_main`, `HOMO_DATASETS` |
| [`__init__.py`](__init__.py) | public train helpers |

## Public exports

```python
from gnn_bench.homo import set_seed, maybe_cap_cuda_memory, run_homo_training
from gnn_bench.homo.sweep import (
    phase_a_main, phase_b_main, sweep_all_main,
    HOMO_DATASETS, homo_dataset_names,
)
```

## Training protocol

| Behaviour | Detail |
|---|---|
| Optimiser | Adam(`lr`, `weight_decay`) |
| Early stop | **validation loss**, patience-bounded |
| Snapshots | primary `spec.metric` on val + test at best-val-loss epoch |
| CUDA | per-process memory fraction **0.92** for **gcn, gat, and sage** (same cap; clean OOM vs host spill). Hetero uses the same fraction in `hetero.train`. |
| Forward | zero-arg `forward_fn()` → node logits |

### Dataset list for `sweep_all`

`HOMO_DATASETS` / `homo_dataset_names()` is an **explicit ordered tuple** of
the 18 production homogeneous datasets (same order as the pre-refactor
`gcn.sweep_all.DATASETS`). It is **not** derived live from
`list_datasets()` excluding HGB. Keep it in sync manually when the
homogeneous registry changes; tests assert name-set equality with
non-`hgb` registry entries and exact order stability.

### Return dict (from `run_homo_training`)

`best_val_loss`, `best_val_metric`, `test_at_best_val`, `status`,
`epoch_at_best_val`, `epochs_run`, `elapsed_sec`.

Model `run_one` adds `dataset`, `split_idx`, `model_seed`, `hparams`,
`metric`, `device`, `num_params`.

## Sweep drivers

| | Homogeneous (`homo.sweep`) | Heterogeneous (`hetero.sweep`) |
|---|---|---|
| Objective key | `best_val_metric` | `best_val_loss` |
| Direction | `spec.score_direction` (maximize) | `minimize` |
| Plateau threshold | absolute `0.0005` | relative `0.005` |
| Phase-B CSV | `val_mean` / `test_mean` | val-loss + micro/macro-F1 |
| Default datasets | 18 homo (`HOMO_DATASETS`) | HGB names (− freebase) |

### Plug-in pattern

```text
<model>/
  model.py           # architecture
  search_space.py    # model-specific axes (e.g. heads, aggr)
  train.py           # HParams + build model + forward_fn + run_homo_training
  sweep_optuna.py    # phase_a_main(...)
  phase_b.py         # phase_b_main(...)
  sweep_all.py       # sweep_all_main(...)
```

Model-specific knobs (`heads` for GAT, `aggr` for SAGE) stay in that
package’s `search_space` + `HParams` + constructor. Shared code never
names them — Optuna suggests a dict, `HParams.from_dict` accepts it,
and `forward_fn` closes over the built module.

## Related docs

- Package map: [../README.md](../README.md)
- Tuning harness: [../tuning/README.md](../tuning/README.md)
- Hetero counterpart: [../hetero/README.md](../hetero/README.md)
