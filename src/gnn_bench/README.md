# `gnn_bench` library

This package is the **shared core** of GNN_Bench. Top-level model folders
(`gcn/`, `gat/`, `sage/`, `hgcn/`, …) are thin integrations: each keeps its
architecture, search space, and a small `run_one` / CLI wrapper. Shared
logic lives here under `src/gnn_bench/`:

- **datasets / metrics / tuning** — registry, scorers, Optuna harness
- **homo** — shared train loop + Phase-A/B/sweep-all drivers for `gcn`/`gat`/`sage`
- **hetero** — shared train loop + Phase-A/B/sweep-all drivers for HGB models

Model-package CLIs are still the public entry points
(`python -m gcn.sweep_optuna`, …); they delegate into `homo` or `hetero`.

If you only need to **run** a sweep, start at the [root README](../../README.md).
This document explains **how the library is structured** and how data flows
through it.

## Subpackages

| Subpackage | Role | Detailed docs |
|---|---|---|
| [`datasets/`](datasets/) | Canonical name → frozen `DatasetSpec` → prepared graph | [datasets/README.md](datasets/README.md) |
| [`metrics/`](metrics/) | Spec-driven scorer and loss factories | [metrics/README.md](metrics/README.md) |
| [`tuning/`](tuning/) | Model-agnostic Optuna Phase-A harness | [tuning/README.md](tuning/README.md) |
| [`homo/`](homo/) | Shared homogeneous train loop + Phase-A/B CLIs | [homo/README.md](homo/README.md) |
| [`hetero/`](hetero/) | Shared HGB train loop, search base, Phase-A/B CLIs | [hetero/README.md](hetero/README.md) |

## Dependency direction

```text
model packages (gcn, gat, sage, hgcn, …)
        │  import
        ▼
   gnn_bench.tuning     gnn_bench.homo     gnn_bench.hetero
        │                      │                  │
        │                      ├──── metrics ─────┤
        │                      └──── datasets ────┘
        └── (reads DatasetSpec budgets / direction)
```

Rules the code follows:

- `datasets` does **not** import `tuning`, `homo`, `hetero`, or any model package.
- `metrics` only needs `DatasetSpec`.
- `tuning` never imports a model implementation and never names model
  hyperparameters. Callers inject a `Space` and a `run_fn`.
- `homo` is shared infrastructure for homogeneous models (`gcn`/`gat`/`sage`);
  model packages call into it, not the reverse.
- `hetero` is shared infrastructure for HGB-style models; model packages
  call into it, not the reverse.
- Top-level model packages may import `gnn_bench.*`. The library must not
  import `gcn`, `gat`, `hgcn`, etc.

## End-to-end data flow

```text
canonical name  (e.g. "cora", "dblp")
        │
        ▼
datasets.get_spec / get_dataset
        │  frozen DatasetSpec + PreparedDataset
        │  (Data for homogeneous graphs, HeteroData for HGB)
        ▼
metrics.get_metric(spec) / get_loss(spec)
        │
        ▼
model package train.run_one(...)
        │  returns dict with best_val_metric / best_val_loss / status / …
        ▼
tuning.tune / run_adaptive_study   (Phase A)
        │  JournalStorage + JSONL under <model>/optuna_runs/
        ▼
model package phase_b              (Phase B)
        │  top-k configs, full epoch budget, more seeds
        ▼
CSV summaries under <model>/optuna_runs/phase_b/
```

## Homogeneous vs heterogeneous paths

**Homogeneous** (Planetoid, Amazon, Coauthor, WebKB, Actor, Platonov-filtered,
Heterophilous — 18 datasets):

1. `get_dataset` loads a PyG `Data` object, materialises one split, applies
   edge/feature transforms and label dtype casts.
2. Model packages (`gcn`, `gat`, `sage`) build the architecture; the shared
   train loop is ``gnn_bench.homo.run_homo_training``.
3. Phase-A optimises **validation metric** (`best_val_metric`, usually
   maximize accuracy or ROC-AUC) via `gnn_bench.homo.sweep` → `tuning`
   with the default absolute plateau threshold.

**Heterogeneous HGB** (`dblp`, `acm`, `imdb`, `freebase` — 4 datasets):

1. `get_dataset` returns a `HeteroData` with the author split already applied
   (val carved from train per seed). Homogeneous split/transform helpers are
   skipped.
2. `hetero.load_hetero_context` builds a device-resident homogeneous view
   (`HomoView`) and applies the CUDA memory-fraction cap.
3. `hetero.run_hetero_training` early-stops on **validation loss** and
   snapshots micro/macro-F1 at the best-val-loss epoch.
4. Phase-A/B CLIs live in `hetero/sweep.py` and are reused by every HGB model
   package. They pass `objective_key="best_val_loss"`, `direction="minimize"`,
   and a **relative** plateau threshold.

Production sweeps use **acm / dblp / imdb**. `freebase` remains registered and
runnable but is excluded from default `sweep_all` (featureless / runtime
outlier). `han` is implemented but memory-infeasible on most HGB graphs — see
[HETERO_OOM_AND_RUNTIME.md](../../HETERO_OOM_AND_RUNTIME.md).

## Public imports

Convenience re-exports from the package root
([`__init__.py`](__init__.py)):

```python
from gnn_bench import (
    __version__,
    SCHEMA_VERSION,
    DatasetSpec,
    PreparedDataset,
    DATASET_REGISTRY,
    get_spec,
    list_datasets,
    get_dataset,
    accuracy,
    roc_auc_binary,
    get_metric,
    get_loss,
)
```

Deeper APIs are imported from subpackages:

```python
from gnn_bench.tuning import tune, PlateauConfig, CategoricalGridSpace
from gnn_bench.homo import run_homo_training, set_seed
from gnn_bench.homo.sweep import phase_a_main, phase_b_main, sweep_all_main
from gnn_bench.hetero import load_hetero_context, run_hetero_training
from gnn_bench.hetero.search_base import hetero_space
from gnn_bench.hetero.sweep import phase_a_main as hetero_phase_a_main
```

## What lives outside `src/`

| Path | Role |
|---|---|
| `gcn/`, `gat/`, `sage/` | Homogeneous model + `train` + Phase-A/B CLIs |
| `hgcn/`, `hgat/`, `rgcn/`, `shgn/`, `han/` | Heterogeneous model packages (thin wrappers around `gnn_bench.hetero`) |
| `tools/` | Profiling, OOM maps, study-repair utilities |
| `scripts/` | Table / homophily / winner analysis helpers |
| `data/` | Local dataset cache (gitignored; created on first download) |

Each model package follows the same shape:

```text
<model>/
  model.py          # architecture
  train.py          # run_one(+ HParams)
  search_space.py   # Space factory
  sweep_optuna.py   # Phase-A CLI
  phase_b.py        # Phase-B CLI
  sweep_all.py      # sequential multi-dataset Phase-A
```

Homogeneous packages delegate the three CLIs to `gnn_bench.homo.sweep`.
Heterogeneous packages delegate the three CLIs to `gnn_bench.hetero.sweep`.
