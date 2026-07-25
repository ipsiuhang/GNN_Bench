# `gnn_bench.datasets`

## Purpose

A single registry → spec → loader pipeline for node-classification
benchmarks. Callers use a canonical lowercase dataset name; the package
looks up a frozen `DatasetSpec`, dispatches to the correct PyG or custom
loader, materialises one split, applies the spec-defined transforms,
casts labels for the selected loss, and returns a `PreparedDataset`.

```text
name
  → registry.get_spec(name)            # frozen DatasetSpec
  → loader path (see below)
  → PreparedDataset(data, spec, split_idx, seed)
```

**Homogeneous families** (`planetoid`, `amazon`, `coauthor`, `webkb`,
`actor`, `heterophilous`, `platonov_filtered`):

```text
_load_raw(spec, root)
  → _split.select_split(...)           # 1-D bool masks
  → _transforms.apply_transforms(...)  # edge → feature → y dtype
```

**HGB family** (`hgb`):

```text
load_hgb(spec, root, seed=seed)        # HeteroData + author split / val carve
  → PreparedDataset                    # skips homo select_split / apply_transforms
```

All operational decisions (split policy, transforms, epoch budgets,
score direction) are encoded declaratively on the spec; the loader
pipeline is a pure function of `(name, root, split_idx, seed)`.

## File map

| File | Role |
|---|---|
| [`spec.py`](spec.py) | frozen `DatasetSpec` + `SCHEMA_VERSION` + type literals |
| [`registry.py`](registry.py) | `_ENTRIES`, `DATASET_REGISTRY`, `list_datasets`, `dataset_names`, `get_spec` |
| [`loader.py`](loader.py) | public `get_dataset`; family dispatch; HGB early branch |
| [`prepared.py`](prepared.py) | frozen `PreparedDataset` (`Data \| HeteroData`) |
| [`_split.py`](_split.py) | `select_split` by `split_policy` |
| [`_transforms.py`](_transforms.py) | edge → feature → y dtype |
| [`_loaders/homophilic.py`](_loaders/homophilic.py) | Planetoid / Amazon / Coauthor |
| [`_loaders/heterophilic.py`](_loaders/heterophilic.py) | WebKB / Actor / Heterophilous |
| [`_loaders/filtered.py`](_loaders/filtered.py) | Platonov-filtered `.npz` wrapper |
| [`_loaders/heterogeneous.py`](_loaders/heterogeneous.py) | HGB `HeteroData` + `HomoView` helpers |

## `DatasetSpec`

`DatasetSpec` is a frozen dataclass defined in [spec.py](spec.py).
Registry metadata is immutable at runtime, so dataset behaviour is
controlled by editing [registry.py](registry.py), not by mutating specs
during training.

| field | purpose |
|---|---|
| `name` | canonical lowercase registry key (e.g. `"cora"`) |
| `family` | loader dispatch family: `"planetoid"`, `"amazon"`, `"coauthor"`, `"webkb"`, `"actor"`, `"heterophilous"`, `"platonov_filtered"`, `"hgb"` |
| `split_policy` | `"fixed"` / `"predefined_10"` / `"random_shchur"` / `"hgb_author"` |
| `num_splits` | number of valid `split_idx` values; also drives tuning run allocation |
| `metric` | primary metric factory key: `"accuracy"`, `"roc_auc_binary"`, or `"micro_f1"` |
| `label_kind` | `"multiclass"`, `"binary"`, or `"multilabel"` |
| `loss_kind` | loss factory key: `"cross_entropy"` or `"bce_logits"` |
| `num_classes` | semantic class count; also used by `"random_shchur"` split generation |
| `out_dim` | model output dim (= `num_classes` for multiclass, `1` for binary BCE) |
| `max_epochs` | full training epoch budget; Phase-A tuning uses `ceil(max_epochs * epoch_frac)`, Phase-B uses the full value |
| `patience` | early-stop patience in epochs; not halved by tuning |
| `score_direction` | `"maximize"` or `"minimize"` — drives Optuna study direction and plateau-improvement sign |
| `feature_transform` | `"none"` / `"row_normalize"` / `"standardize_per_split"` |
| `edge_transform` | `"none"` / `"to_undirected"` |
| `train_per_class` | only used by `"random_shchur"`; nodes per class for train mask |
| `val_per_class` | only used by `"random_shchur"`; nodes per class for val mask |
| `target_type` | only used by `"hgb_author"`; the HeteroData node type carrying labels (e.g. `"author"`, `"paper"`, `"movie"`) |
| `multi_label` | only used by HGB multilabel datasets (`imdb`); selects BCE multilabel handling |
| `metrics` | tuple of all reported metrics for the spec (e.g. `("micro_f1", "macro_f1")` for HGB) |

`max_epochs`/`patience` matter because the tuning harness reads them
off the spec and forwards them into every `run_fn` call, so each dataset
trains for the budget its literature recommends (200/10 for
Planetoid-style, 1000/100 for Platonov-style, 300/30 for HGB). `score_direction` must
agree with `metric`; it exists so the tuning harness — which compares
trial values against a running best — can support minimisation metrics
(e.g. cross-entropy loss) without code changes if such a spec is added
later. All 22 currently registered datasets use `"maximize"`.

## Registered datasets (22)

18 homogeneous (single-graph) datasets plus 4 heterogeneous HGB datasets
(`dblp`, `acm`, `imdb`, `freebase`).

| name | family | task | num_classes | num_splits | metric | max_epochs | patience |
|---|---|---|---:|---:|---|---:|---:|
| `cora` | `planetoid` | multiclass | 7 | 1 | `accuracy` | 200 | 10 |
| `citeseer` | `planetoid` | multiclass | 6 | 1 | `accuracy` | 200 | 10 |
| `pubmed` | `planetoid` | multiclass | 3 | 1 | `accuracy` | 200 | 10 |
| `computers` | `amazon` | multiclass | 10 | 10 | `accuracy` | 200 | 10 |
| `photo` | `amazon` | multiclass | 8 | 10 | `accuracy` | 200 | 10 |
| `cs` | `coauthor` | multiclass | 15 | 10 | `accuracy` | 200 | 10 |
| `physics` | `coauthor` | multiclass | 5 | 10 | `accuracy` | 200 | 10 |
| `texas` | `webkb` | multiclass | 5 | 10 | `accuracy` | 200 | 10 |
| `wisconsin` | `webkb` | multiclass | 5 | 10 | `accuracy` | 200 | 10 |
| `cornell` | `webkb` | multiclass | 5 | 10 | `accuracy` | 200 | 10 |
| `actor` | `actor` | multiclass | 5 | 10 | `accuracy` | 200 | 10 |
| `chameleon_filtered` | `platonov_filtered` | multiclass | 5 | 10 | `accuracy` | 1000 | 100 |
| `squirrel_filtered` | `platonov_filtered` | multiclass | 5 | 10 | `accuracy` | 1000 | 100 |
| `roman_empire` | `heterophilous` | multiclass | 18 | 10 | `accuracy` | 1000 | 100 |
| `amazon_ratings` | `heterophilous` | multiclass | 5 | 10 | `accuracy` | 1000 | 100 |
| `questions` | `heterophilous` | binary | 2 | 10 | `roc_auc_binary` | 1000 | 100 |
| `minesweeper` | `heterophilous` | binary | 2 | 10 | `roc_auc_binary` | 1000 | 100 |
| `tolokers` | `heterophilous` | binary | 2 | 10 | `roc_auc_binary` | 1000 | 100 |
| `dblp` | `hgb` | multiclass | 4 | 1 | `micro_f1` | 300 | 30 |
| `acm` | `hgb` | multiclass | 3 | 1 | `micro_f1` | 300 | 30 |
| `imdb` | `hgb` | multilabel | 5 | 1 | `micro_f1` | 300 | 30 |
| `freebase` | `hgb` | multiclass | 7 | 1 | `micro_f1` | 300 | 30 |

The four HGB datasets use the fixed author split (`hgb_author`,
`num_splits=1`), so the tuning harness auto-allocates 10 seeds (Phase A) /
30 seeds (Phase B). They are swept via the heterogeneous model packages
(`hgcn`/`hgat`/`rgcn`/`shgn`); `freebase` is registered but excluded from
the production sweep (featureless → OOM/runtime outlier). `imdb` is
multilabel (BCE). Each HGB spec reports both `micro_f1` (primary) and
`macro_f1` via its `metrics` tuple.

## Split policies

| Policy | Who uses it | What happens |
|---|---|---|
| `fixed` | Planetoid (`cora`, `citeseer`, `pubmed`) | Raw data already has 1-D bool masks; validated and returned. |
| `predefined_10` | WebKB, Actor, Platonov-filtered, Heterophilous | Slice column `split_idx` from `[N, K]` (or transposed `[K, N]`) mask matrices. |
| `random_shchur` | Amazon, Coauthor | Deterministic per-class train/val draw (`train_per_class` / `val_per_class`); rest is test. Seeded via blake2s(`name`, `split_idx`, `seed`) so results are stable across processes. |
| `hgb_author` | HGB (`dblp`, `acm`, `imdb`, `freebase`) | Handled inside `load_hgb`, not `select_split`. Uses PyG author train/test masks; carves validation from train per `seed`. |

## Transforms (homogeneous path only)

Order in [`_transforms.apply_transforms`](_transforms.py):

1. **edge** — `none` or `to_undirected`
2. **feature** — `none`, `row_normalize` (L1 per row; Planetoid), or
   `standardize_per_split` (μ/σ fit on **current** train mask only)
3. **label dtype** — `long` for `cross_entropy`, `float` for `bce_logits`

HGB graphs skip this module; feature alignment is done later by
`hetero.InputProjection` on the homogeneous view.

## API

```python
from gnn_bench.datasets import (
    DATASET_REGISTRY, DatasetSpec, PreparedDataset,
    get_dataset, get_spec, list_datasets,
)

specs = list_datasets()                       # list[DatasetSpec]
spec  = get_spec("cora")                      # frozen DatasetSpec
prepared = get_dataset(
    "cora", root="data", split_idx=0, seed=0,
)
```

### `list_datasets()`

Returns all 22 `DatasetSpec` objects in registry order. Pass the optional
`family` argument to filter (e.g. `list_datasets(family="hgb")`).

### `dataset_names(family=None)`

Returns canonical name strings only (used by hetero `sweep_all`).

### `get_spec(name)`

Returns the frozen `DatasetSpec` for a canonical lowercase name. Unknown
names raise `KeyError` listing the available registry keys.

### `get_dataset(name, root, *, split_idx=0, seed=0)`

Loads and prepares one dataset split.

- `name` — canonical lowercase registry name.
- `root` — dataset cache root. Family loaders create subdirectories under
  this root (e.g. `data/Planetoid`, `data/HGB`).
- `split_idx` — selected split in `[0, spec.num_splits)`. Out-of-range
  values raise `IndexError`.
- `seed` — used by `"random_shchur"` and by HGB val carving.

Return type:

```python
from dataclasses import dataclass
from torch_geometric.data import Data, HeteroData
from gnn_bench.datasets import DatasetSpec

@dataclass(frozen=True)
class PreparedDataset:
    data: Data | HeteroData
    spec: DatasetSpec
    split_idx: int
    seed: int
```

For homogeneous datasets, `prepared.data` is a PyG `Data` with selected
1-D boolean `train_mask`, `val_mask`, `test_mask`. Transforms and label
dtype casts are already applied (`cross_entropy` → long labels;
`bce_logits` → float labels).

For HGB datasets, `prepared.data` is a `HeteroData`. Downstream training
goes through [`gnn_bench.hetero`](../hetero/README.md)
(`load_hetero_context` → homogeneous view on device).

## Adding a new dataset

1. Implement a raw loader that returns a PyG `Data` object containing
   `x`, `edge_index`, `y`, and masks compatible with your chosen
   `split_policy`. Place it in **one** of the existing category modules
   under `_loaders/`:
   - [_loaders/homophilic.py](_loaders/homophilic.py) — currently
     dispatches `planetoid`, `amazon`, `coauthor`.
   - [_loaders/heterophilic.py](_loaders/heterophilic.py) — currently
     dispatches `webkb`, `actor`, `heterophilous`.
   - [_loaders/filtered.py](_loaders/filtered.py) — currently dispatches
     `platonov_filtered`.
   - [_loaders/heterogeneous.py](_loaders/heterogeneous.py) — currently
     dispatches `hgb` (returns a `HeteroData` with per-type features).

   Or add a brand-new category module and export its top-level
   `load_<category>` from [_loaders/__init__.py](_loaders/__init__.py).
2. If the dataset's family is new, add the family string to the
   `Family` literal in [spec.py](spec.py) and route it in `_load_raw()`
   in [loader.py](loader.py) by adding it to the appropriate
   `_HOMO_FAMILIES` / `_HETERO_FAMILIES` / `_FILTERED_FAMILIES` set
   (or a new category set if you added a new module).
3. Append a `DatasetSpec(...)` entry to `_ENTRIES` in
   [registry.py](registry.py). Set canonical name, family, split policy,
   number of splits, metric, label/loss kind, class count, output
   dimension, budgets, score direction, and transforms.
4. Bump the `assert len(DATASET_REGISTRY) == 22` invariant.
5. Ensure split data matches the chosen `split_policy`:
   - `"fixed"` expects existing 1-D boolean `train_mask`, `val_mask`,
     `test_mask` on the raw `Data`.
   - `"predefined_10"` accepts `[N, K]` mask matrices (or `[K, N]`,
     which are transposed by the loader) and slices column `split_idx`.
   - `"random_shchur"` requires `train_per_class` and `val_per_class` on
     the spec; the splitter regenerates deterministic masks per seed.
6. Add or update tests covering registry validity, split materialisation,
   and a smoke load for the new dataset.

## Platonov-filtered (`chameleon_filtered`, `squirrel_filtered`)

These use the custom `PlatonovFilteredDataset` wrapper in
[_loaders/filtered.py](_loaders/filtered.py). The wrapper downloads
filtered `.npz` files from the Yandex Research heterophilous-graphs
repository on first use and converts them into a one-graph PyG
`InMemoryDataset`.

Expected `.npz` keys: `node_features` (N, F), `node_labels` (N,),
`edges` (E, 2), `train_masks`, `val_masks`, `test_masks`. The loader
transposes masks from `(K, N)` to `(N, K)` so the shared
`predefined_10` split logic can select one column. The registry applies
`edge_transform="to_undirected"` and
`feature_transform="standardize_per_split"` to both filtered datasets.

The original Pei 2020 `chameleon` and `squirrel` are intentionally
**not** registered: Platonov 2023 §3.1 showed their splits contain
train/val/test duplicate-node leakage, so any number obtained on them
is unreliable. Use the filtered variants instead. The same review also
motivates the absence of `wikics` from the current registry — its
20-split protocol with a shared test mask complicates std calculations
and early stopping; homophilic coverage is already provided by
Planetoid (3) + Amazon (2) + Coauthor (2).

## Score direction

`score_direction` controls the Optuna study direction and plateau
comparison logic in [gnn_bench.tuning](../tuning/README.md). It is
stored on the dataset spec because the tuning harness is model-agnostic
and reads optimisation direction from dataset metadata only. All 22
currently registered datasets use `"maximize"` (accuracy, binary ROC-AUC,
and micro-F1 are all larger-is-better).
