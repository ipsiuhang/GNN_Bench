# `gnn_bench.hetero`

## Purpose

Shared infrastructure for **HGB-style heterogeneous** node-classification
models (`hgcn`, `hgat`, `rgcn`, `shgn`, `han`). Each model package keeps only
its architecture + a thin `run_one`; this package owns:

1. Per-type input projection
2. Homogeneous-view materialisation and device placement
3. The val-loss early-stopping train loop
4. The trimmed Phase-A base search grid
5. Phase-A / Phase-B / sweep-all CLI drivers

Homogeneous models (`gcn`, `gat`, `sage`) do **not** use this package.

## File map

| File | Role |
|---|---|
| [`input_proj.py`](input_proj.py) | `InputProjection` — per-type `Linear` or `Embedding` → `[N, hidden]` |
| [`train.py`](train.py) | `HeteroContext`, `load_hetero_context`, `run_hetero_training`, `set_seed` |
| [`search_base.py`](search_base.py) | `BASE_AXES`, `hetero_space(*extra_axes)` |
| [`sweep.py`](sweep.py) | `phase_a_main`, `phase_b_main`, `sweep_all_main` |
| [`__init__.py`](__init__.py) | public train/projection exports (not the CLI helpers) |

## Public exports

```python
from gnn_bench.hetero import (
    InputProjection,
    HeteroContext,
    load_hetero_context,
    run_hetero_training,
    set_seed,
)
from gnn_bench.hetero.search_base import hetero_space, BASE_AXES
from gnn_bench.hetero.sweep import phase_a_main, phase_b_main, sweep_all_main
```

## Data path: HeteroData → device view

```text
get_dataset(name, root, split_idx, seed=split_idx)   # HeteroData + hgb_author split
        │
        ▼
to_homogeneous(data, target_type)   # datasets._loaders HomoView
        │  per-type feature blocks, global edge_index / edge_type,
        │  y + masks on the contiguous target-type block
        ▼
load_hetero_context(...)
        │  optional CUDA memory fraction 0.92
        │  move tensors to device
        ▼
HeteroContext(spec, view, features_list, edge_index, edge_type, y, masks)
```

`load_hetero_context` always loads with `seed=split_idx` so the val carve is
stable per `(dataset, split_idx)` and independent of the model seed.

### Why the memory fraction cap?

On Windows WDDM, an over-budget allocation can silently spill to system RAM
(~10–25× slowdown) instead of raising OOM. Capping the allocator at **0.92**
of VRAM forces a clean `torch.cuda.OutOfMemoryError`. The tuning harness
records OOM trials as PRUNED with `oom=True` and steers TPE away. Details and
profiled frontiers: [HETERO_OOM_AND_RUNTIME.md](../../../HETERO_OOM_AND_RUNTIME.md).

## `InputProjection`

HGB protocol (Lv et al., KDD 2021): each node type has its own map into a
shared hidden width, then blocks are concatenated for homogeneous-style convs.

- Types **with** features → `nn.Linear(in_dim, hidden)`
- Types **without** features → `nn.Embedding(num_nodes, hidden)`  
  (avoids materialising a dense identity; critical on Freebase-scale graphs)

## `run_hetero_training`

Common loop used by every HGB model package:

| Behaviour | Detail |
|---|---|
| Optimiser | Adam(`lr`, `weight_decay`) |
| Early stop | **validation loss** (not accuracy), patience-bounded |
| Snapshots | micro-F1 + macro-F1 on val and test at the lowest-val-loss epoch |
| Multi-label | IMDB: BCE-with-logits on `[N, C]` float targets |
| Forward | zero-arg `forward_fn()` → target-node logits |

### Return dict (consumed by tuning / Phase-B)

| Key | Meaning |
|---|---|
| `best_val_loss` | Phase-A objective (minimize) |
| `best_val_metric` | val micro-F1 at best-val-loss epoch |
| `best_val_macro` | val macro-F1 snapshot |
| `test_at_best_val` | test micro-F1 snapshot |
| `test_macro` | test macro-F1 snapshot |
| `status` | `"max_epochs"` / `"patience"` / `"nan"` / … |
| `epoch_at_best_val`, `epochs_run`, `elapsed_sec` | bookkeeping |

## Search space base

[`search_base.py`](search_base.py) is the single source of truth for the
**trimmed** heterogeneous base grid (the library must not import `gcn/`):

```text
num_layers   ∈ {1, 2, 3}
hidden_dim   ∈ {64, 128, 256}
dropout      ∈ {0.1, 0.3, 0.5, 0.7}
lr           ∈ {1e-2, 1e-3, 1e-4, 1e-5}
weight_decay ∈ {1e-3, 1e-4, 1e-5}
→ 3 × 3 × 4 × 4 × 3 = 432 cells
```

Dropped relative to the homogeneous GCN 960-cell grid: `num_layers=4`,
`hidden_dim=512`, `dropout=0.9`, `weight_decay=1e-2`.

```python
from gnn_bench.hetero.search_base import hetero_space

space = hetero_space()                    # HGCN: 432
space = hetero_space(("heads", (4, 8)))   # model-specific axes appended
```

Approximate production grids: **hgcn 432**, **hgat 864** (+heads),
**rgcn 1296** (+num_bases), **shgn 1728** (+heads, edge_emb_dim; beta fixed).

## Sweep drivers ([`sweep.py`](sweep.py))

Heterogeneous CLIs mirror the homogeneous ones but change the objective:

| | Homogeneous (`gcn`, …) | Heterogeneous (`hetero.sweep`) |
|---|---|---|
| Objective key | `best_val_metric` | `best_val_loss` |
| Direction | `spec.score_direction` (maximize) | `minimize` |
| Plateau threshold | absolute `0.0005` | relative `0.005` (0.5%) |
| Phase-B ranking | best metric | lowest val loss |
| Phase-B report | test metric mean/std | test micro/macro-F1 |

### Phase A — `phase_a_main`

Thin packages call:

```python
# e.g. hgcn/sweep_optuna.py
phase_a_main(
    model_tag="hgcn",
    space=hgcn_space(),
    run_one=run_one,
    hparams_cls=HParams,
)
```

Defaults (match argparse): `--data-root ./data`, `--device cuda`,
`--storage-dir <tag>/optuna_runs`, `--jsonl-dir <tag>/optuna_runs/jsonl`,
`--n-seeds 10`, `--startup 50`, `--patience 50`, `--threshold 0.005`,
`--epoch-frac 0.5`.

### Phase B — `phase_b_main`

Re-evaluates the **lowest** Phase-A val-loss configs (`--top-k` default 10)
at full `spec.max_epochs` / `spec.patience` over `--n-runs` (default 30)
seeds. Writes:

```text
<out-dir>/<dataset>_top<k>.csv
<out-dir>/summary.csv          # best row appended
```

### sweep-all — `sweep_all_main`

Sequential subprocess Phase-A over HGB dataset names. Default set is
`dataset_names("hgb")` minus `exclude`.

Production packages exclude **`freebase`**:

```python
# hgcn/hgat/rgcn/shgn sweep_all
exclude=["freebase"]
```

`han` also excludes freebase (unsupported / infeasible). Override with
`--datasets freebase` when you intentionally want it.

## How a model package plugs in

```text
<model>/
  model.py           # nn.Module using InputProjection + convs
  train.py           # HParams + run_one → load_hetero_context + run_hetero_training
  search_space.py    # hetero_space(... extra axes ...)
  sweep_optuna.py    # phase_a_main(...)
  phase_b.py         # phase_b_main(...)
  sweep_all.py       # sweep_all_main(..., exclude=["freebase"])
```

`run_one` must return the dict shape expected by `run_hetero_training` (or a
compatible superset). The sweep adapter wraps `HParams.from_dict` so the
generic tuning harness only sees plain dicts.

## Production scope

| Included by default | Notes |
|---|---|
| Models: `hgcn`, `hgat`, `rgcn`, `shgn` | Shared drivers above |
| Datasets: `acm`, `dblp`, `imdb` | `sweep_all` excludes freebase |
| `freebase` | Registered; on-demand via `--dataset` / `--datasets` |
| `han` | Implemented; excluded from production (metapath densification OOM) |

Authoritative OOM/runtime tables:
[HETERO_OOM_AND_RUNTIME.md](../../../HETERO_OOM_AND_RUNTIME.md).

## Related docs

- Dataset registry / HGB specs: [datasets/README.md](../datasets/README.md)
- Optuna harness contract: [tuning/README.md](../tuning/README.md)
- Metrics / F1: [metrics/README.md](../metrics/README.md)
- Package map: [../README.md](../README.md)
