# GNN_Bench

Node-classification benchmarking on top of [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/).
GNN_Bench gives you one path from a canonical dataset name to prepared
graph data, frozen dataset metadata, metric/loss factories, and a
model-agnostic Optuna tuning harness.

The shared library lives under `src/gnn_bench/`. Each top-level model
folder is a thin integration: architecture + search space + `train.run_one`
+ Phase-A/Phase-B CLIs. Homogeneous packages (`gcn`/`gat`/`sage`) delegate
shared training and sweep drivers to `gnn_bench.homo`; heterogeneous
packages delegate to `gnn_bench.hetero`. You still run
`python -m gcn.sweep_optuna` (etc.) — those modules are entry points, not
dead code.

| Kind | Packages | Default datasets |
|------|----------|------------------|
| Homogeneous | `gcn`, `gat`, `sage` | 18 single-graph datasets |
| Heterogeneous (HGB) | `hgcn`, `hgat`, `rgcn`, `shgn` | `acm`, `dblp`, `imdb` (production) |
| Implemented, not production-swept | `han` | memory-infeasible on most HGB graphs |

`freebase` is registered and runnable on demand but excluded from default
hetero `sweep_all` (featureless / runtime outlier). See
[HETERO_OOM_AND_RUNTIME.md](HETERO_OOM_AND_RUNTIME.md).

## Repository layout

```text
GNN_Bench/
├─ src/gnn_bench/
│  ├─ datasets/   # registry, loaders, splits, transforms
│  ├─ metrics/    # scorer + loss factories
│  ├─ tuning/     # Optuna Phase-A harness
│  ├─ homo/       # shared homogeneous train loop + Phase-A/B drivers
│  └─ hetero/     # shared HGB train loop + Phase-A/B drivers
├─ gcn/  gat/  sage/                 # homogeneous model packages
├─ hgcn/ hgat/ rgcn/ shgn/ han/      # heterogeneous model packages
├─ scripts/       # table / homophily / winner analysis helpers
├─ tools/         # profiling, OOM maps, study repair
├─ data/          # dataset cache (gitignored; created on first use)
└─ pyproject.toml
```

## Requirements

- Python `>=3.10`
- CUDA-capable GPU + drivers for the default stack (CUDA **12.8** / `cu128`),
  or a CPU-only machine if you pass `--device cpu`
- Dependencies declared in [`pyproject.toml`](pyproject.toml):
  PyTorch `>=2.2`, PyTorch Geometric `>=2.4`, Optuna `>=4.0`,
  scikit-learn, NumPy, PyYAML

**Important:** bare `uv pip install -e .` often installs **CPU-only**
PyTorch from PyPI (`torch=...+cpu`). CUDA wheels come from
[PyTorch’s wheel index](https://download.pytorch.org/whl/cu128), not from
a PEP 621 pin alone. Use the two-step install below (or the helper script).

## Install

### Default path (Windows / Linux, CUDA 12.8)

From a clone of **this** repository (repo root):

```powershell
git clone https://github.com/ipsiuhang/GNN_Bench.git
cd GNN_Bench
uv venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate

# 1) CUDA PyTorch FIRST (required for --device cuda)
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 2) then the package (won't replace CUDA torch if already satisfied)
uv pip install -e .

# 3) verify
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expect: ...+cu128  True
```

One-shot helper (creates `.venv` if needed, installs torch then `-e .`):

```powershell
.\scripts\install_cuda.ps1
# or: .\scripts\install_cuda.ps1 -CudaTag cu121
```

```bash
./scripts/install_cuda.sh
# or: ./scripts/install_cuda.sh cu121
```

### CPU-only fallback

```powershell
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
uv pip install -e .
# then always pass --device cpu on train/sweep CLIs
```

Plain `uv pip install -e .` without a prior CUDA torch install is also a
CPU path — fine for laptops/CI, **not** for GPU runs.

### CUDA tag overrides

| Tag | When to use |
|-----|-------------|
| `cu128` (default) | Current default; matches stacks like `2.x+cu128` on recent NVIDIA drivers |
| `cu124` / `cu121` | Older drivers if `cu128` wheels fail to run |
| `cpu` | No GPU |

Do **not** rely on bare `uv pip install -e .` for GPU work.

Editable install is required so `import gnn_bench` and
`python -m gcn.sweep_optuna` resolve. Forking or cloning alone is not
enough — dependencies and package metadata come from the install step.

`requirements.txt` mirrors the runtime pins for convenience; **pyproject.toml
is the source of truth**. If `--device cuda` is used with a CPU-only torch
build, trainers fail fast with an install hint (instead of opaque CUDA errors
across Optuna trials).

## Quick start (library API)

```python
from gnn_bench.datasets import get_dataset
from gnn_bench.metrics import get_loss, get_metric

prepared = get_dataset("cora", root="data", split_idx=0, seed=0)
data = prepared.data          # PyG Data (or HeteroData for HGB names)
spec = prepared.spec

metric_fn = get_metric(spec)
loss_fn = get_loss(spec)

print(spec.name, spec.num_classes, spec.metric, spec.loss_kind)
```

`prepared.data` for homogeneous graphs has 1-D boolean `train_mask`,
`val_mask`, and `test_mask`. The frozen `DatasetSpec` selects metric,
loss, label shape, output dim, split policy, transforms, epoch budget,
patience, and Optuna score direction.

List or filter the registry:

```python
from gnn_bench import list_datasets, get_spec

print([s.name for s in list_datasets()])
print([s.name for s in list_datasets(family="hgb")])
print(get_spec("dblp").target_type, get_spec("dblp").metrics)
```

## Datasets (22)

| Group | Count | Names (canonical) |
|-------|------:|-------------------|
| Homogeneous | 18 | `cora`, `citeseer`, `pubmed`, `computers`, `photo`, `cs`, `physics`, `texas`, `wisconsin`, `cornell`, `actor`, `chameleon_filtered`, `squirrel_filtered`, `roman_empire`, `amazon_ratings`, `questions`, `minesweeper`, `tolokers` |
| Heterogeneous HGB | 4 | `dblp`, `acm`, `imdb`, `freebase` |

Authoritative field-level table (metrics, splits, budgets, transforms):
[src/gnn_bench/datasets/README.md](src/gnn_bench/datasets/README.md).

First load downloads into `./data` (gitignored). Override the cache root
with `--data-root` on CLIs.

## Running benchmarks

Run commands from the **repo root** after the editable install.
Every model package exposes the same three entry points:
`sweep_optuna` (Phase A), `sweep_all` (sequential Phase A), `phase_b`.

### Homogeneous (metric maximize)

Phase-A adaptive Optuna sweep (one dataset):

```powershell
python -m gcn.sweep_optuna --dataset cora --device cuda
```

Same pattern for GAT / GraphSAGE:

```powershell
python -m gat.sweep_optuna --dataset cora --device cuda
python -m sage.sweep_optuna --dataset cora --device cuda
```

All 18 homogeneous datasets (resume-safe; tees logs to
`<model>/optuna_runs/<dataset>_phase_a.log`):

```powershell
python -m gcn.sweep_all --device cuda
```

Phase-B re-evaluation of the top Phase-A configs (default top-10,
30 runs each):

```powershell
python -m gcn.phase_b --dataset cora --device cuda
```

**Defaults (homogeneous Phase A):** `--data-root ./data`,
`--storage-dir <model>/optuna_runs`, `--jsonl-dir <model>/optuna_runs/jsonl`,
`--n-seeds 10`, `--startup 50`, `--patience 50`, `--threshold 0.0005`
(absolute), `--epoch-frac 0.5`.

**Phase B defaults:** `--top-k 10`, `--n-runs 30`,
`--out-dir <model>/optuna_runs/phase_b`.

**CUDA memory:** `gcn`, `gat`, and `sage` use the same per-process VRAM
cap (**0.92**) so over-budget cells raise a clean OOM instead of slow
host spill (see `gnn_bench.homo.train.maybe_cap_cuda_memory`).

**Homogeneous dataset list:** `sweep_all` uses the explicit
`HOMO_DATASETS` tuple in `gnn_bench.homo.sweep` (18 names, fixed order) —
not an automatic “all non-HGB registry entries” query. Adding a new
homogeneous dataset to the registry does **not** add it to `sweep_all`
until that tuple is updated.

Search grids (examples): GCN 960 cells; GAT 3840 (+`heads`); SAGE 1920 (+`aggr`).

### Heterogeneous HGB (validation-loss minimize)

```powershell
python -m hgcn.sweep_optuna --dataset dblp --device cuda
python -m hgcn.sweep_all --device cuda
python -m hgcn.phase_b --dataset dblp --device cuda
```

Replace `hgcn` with `hgat`, `rgcn`, or `shgn` as needed.

Hetero Phase-A optimises **`best_val_loss`** (minimize) with a
**relative** plateau threshold default `0.005`. Phase-B ranks by lowest
val loss and reports test micro/macro-F1. Default `sweep_all` skips
`freebase`; pass `--datasets freebase` to force it.

Shared hetero base grid: **432** cells (model-specific axes stack on top).
Details: [src/gnn_bench/hetero/README.md](src/gnn_bench/hetero/README.md).

### Outputs

```text
<model>/optuna_runs/<dataset>.log           # Optuna JournalStorage (resumable)
<model>/optuna_runs/jsonl/<dataset>.jsonl   # append-only trial log
<model>/optuna_runs/<dataset>_phase_a.log   # tee from sweep_all
<model>/optuna_runs/phase_b/<dataset>_topK.csv
<model>/optuna_runs/phase_b/summary.csv
```

These directories are gitignored. Rerunning Phase-A resumes from JournalStorage.

## Library internals

How the core package is structured (data flow, subpackages, homo vs hetero):

- [src/gnn_bench/README.md](src/gnn_bench/README.md) — package map
- [src/gnn_bench/datasets/README.md](src/gnn_bench/datasets/README.md) — registry & loaders
- [src/gnn_bench/metrics/README.md](src/gnn_bench/metrics/README.md) — scorers & losses
- [src/gnn_bench/tuning/README.md](src/gnn_bench/tuning/README.md) — Optuna harness contract
- [src/gnn_bench/homo/README.md](src/gnn_bench/homo/README.md) — homogeneous shared stack
- [src/gnn_bench/hetero/README.md](src/gnn_bench/hetero/README.md) — HGB shared stack

## Other documents

- [HETERO_OOM_AND_RUNTIME.md](HETERO_OOM_AND_RUNTIME.md) — profiled OOM/runtime expectations for heterogeneous sweeps (RTX 4090): production scope, excluded HAN/freebase, expected OOMs, rough wall-clock

## Citation

When reporting results, cite the underlying datasets and the major tooling
(PyTorch, PyG, Optuna). GNN_Bench provides wrappers, metadata, factories,
and the sweep harness; it does not replace dataset or framework citations.

## License

[MIT](LICENSE)
