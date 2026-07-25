# `gnn_bench.tuning`

## Purpose

A dependency-inverted Optuna sweep harness for node-classification
experiments. The package is model-agnostic on **two** axes: callers
inject both a `run_fn` (what to train) **and** a `Space` (which
hyperparameters to search over). The tuning code never imports a
model implementation and never names a hyperparameter. The reference
GCN integration lives outside this package in
[gcn/sweep_optuna.py](../../../../gcn/sweep_optuna.py),
[gcn/search_space.py](../../../../gcn/search_space.py), and
[gcn/phase_b.py](../../../../gcn/phase_b.py). Homogeneous packages
delegate CLIs through [homo/sweep.py](../homo/sweep.py); heterogeneous
models reuse the same harness through
[hetero/sweep.py](../hetero/sweep.py) with a different objective key.

## File map

| File | Role |
|---|---|
| [`tune.py`](tune.py) | `tune`, `run_adaptive_study` — study loop, collisions, plateau, resume |
| [`objective.py`](objective.py) | `build_objective`, `phase_a_runs`, `phase_b_runs` |
| [`space.py`](space.py) | `Space` protocol, `CategoricalGridSpace` |
| [`plateau.py`](plateau.py) | `PlateauConfig` (absolute or relative improvement) |
| [`pruners.py`](pruners.py) | `TwoLevelPruner` |
| [`storage.py`](storage.py) | JournalStorage factory (Windows-safe lock) |

## Architecture

```text
caller script  (e.g. gcn/sweep_optuna.py)
        │   injects  run_fn(dataset, split_idx, model_seed, hparams_dict,
        │                   *, data_root, device)
        │   injects  space: Space   (e.g. gcn_space())
        ▼
gnn_bench.tuning.tune(...)  or  run_adaptive_study(...)
        │   creates Study (TPESampler + TwoLevelPruner + JournalStorage)
        │   pre-enqueues n_startup_trials random-unseen cells
        │     (sampling without replacement, via space.random_unseen)
        │   ask/tell loop with space.cell_key for collision detection;
        │     collisions are told PRUNED so TPE self-corrects
        │   rolling per-trial plateau stop after cfg.initial trials
        ▼
objective.build_objective(...)
        │   space.suggest(trial) → categorical hparams
        │   injects max_epochs and patience into hparams_dict
        │   for (split_idx, model_seed) in runs:
        ▼
USER-SUPPLIED run_fn(...)
        returns {"best_val_metric": float, "status": str, ...}
        │
        ▼  median over non-NaN seeds → trial value
```

The two arrows in are the dependency-inversion boundaries: anything
trainable that returns `best_val_metric`, and any finite categorical
grid expressed as a `Space`, can be swept.

## Search space ([space.py](space.py))

The tuning package defines only a **generic protocol** — model-specific
knobs (`num_layers`, `hidden_dim`, `heads`, …) belong in the caller's
space, not here.

```python
class Space(Protocol):
    @property
    def grid_size(self) -> int: ...
    @property
    def param_names(self) -> tuple[str, ...]: ...

    def suggest(self, trial) -> dict[str, Any]: ...
    def cell_key(self, params: dict) -> tuple: ...
    def all_cells(self) -> Iterable[dict]: ...
    def random_unseen(self, seen: set[tuple],
                      rng: random.Random) -> dict | None: ...
```

The reference implementation, `CategoricalGridSpace`, takes an ordered
tuple of `(name, values)` axes:

```python
from gnn_bench.tuning import CategoricalGridSpace

space = CategoricalGridSpace(axes=(
    ("num_layers",   (1, 2, 3, 4)),
    ("hidden_dim",   (64, 256, 512)),
    ("dropout",      (0.1, 0.3, 0.5, 0.7, 0.9)),
    ("lr",           (1e-2, 1e-3, 1e-4, 1e-5)),
    ("weight_decay", (1e-2, 1e-3, 1e-4, 1e-5)),
))
assert space.grid_size == 960
```

* `suggest(trial)` calls `trial.suggest_categorical` on every axis so
  TPE treats every dimension as discrete and `cell_key` collisions are
  exact.
* `all_cells()` enumerates the full Cartesian product in axis-declaration
  order.
* `cell_key(params)` is type-coerced from the first element of each
  axis (`bool` / `int` / `float` / verbatim), so JournalStorage
  round-trips — which promote stored `int` to `float` — hash equal.

The canonical GCN 5-D 960-cell grid lives in
[gcn/search_space.py](../../../../gcn/search_space.py) as
`gcn_space()`. Other models add their own factory (e.g. `gat_space()`)
with a `heads` axis, without touching this package.

## Collision prevention

`run_adaptive_study()` tracks two disjoint sets:

* `seen` — every cell whose trial has reached a *finished* state
  (`COMPLETE`, `PRUNED`, or `FAIL`). This is the collision-check set.
  A key is added to `seen` **only after** the trial completes.
* `already_enqueued` — every cell with a `WAITING` or `RUNNING` trial
  recovered on resume. Used only to skip duplicate enqueues; **not**
  added to `seen` because the trial hasn't completed yet (otherwise
  `ask()` would pop the WAITING trial and immediately self-collide).

When Optuna re-proposes a cell already in `seen`, the trial is told
`PRUNED` (not `FAIL` — see *Why PRUNED, not FAIL* below) with
`user_attr["collision"]=True`, and `n_collisions` is incremented.
**Collisions do not consume the Phase-A budget counter or the plateau
patience.** No random "fresh cell" is enqueued in the collision branch
— TPE self-corrects from the PRUNED feedback on the next `ask()`.

Grid exhaustion is detected directly via `len(seen) >= space.grid_size`
inside the collision branch; the loop then exits with
`stopped_by == "budget"`.

On resume, `seen` is recovered from every persisted trial whose state
is `COMPLETE`, `PRUNED`, or `FAIL`, and the collision counter is
rebuilt by scanning **both** `PRUNED` and `FAIL` trials for
`user_attrs["collision"]` (legacy logs may have stored collisions as
`FAIL`).

## Why PRUNED, not FAIL

Optuna 4.x `TPESampler` builds its Parzen estimators from trials in
states `(COMPLETE, PRUNED)` only — `FAIL` trials are invisible to the
sampler. A `PRUNED` trial with no `intermediate_values` is assigned a
constant worst-pruned sort score by Optuna's internal
`_get_pruned_trial_score`. In the regime this harness runs in
(`n_below` allocated from completes first, then padded with pruned
trials in worst-first order), a collision-PRUNED trial normally lands
in the `above_trials` bucket that feeds `g(x)`, telling TPE "this cell
is bad". On the next `ask()` TPE moves elsewhere.

Telling `FAIL` gives TPE zero feedback, so it re-proposes the same
cell on the next ask and the collision count grows unbounded. This is
why no random "fresh cell" needs to be enqueued in the collision
branch: the PRUNED feedback alone is sufficient for TPE to converge
away from a collided cell.

## Startup sampling without replacement

TPE's built-in random startup samples each categorical dimension
independently, so on a small grid (e.g. 960 cells with 50 startup
trials) a few collisions are statistically expected during startup,
wasting budget that would otherwise be informative observations.

Before the main ask/tell loop, `run_adaptive_study()` pre-enqueues
`max(0, n_startup_trials - n_done)` random-unseen cells via
`space.random_unseen(...)` + `study.enqueue_trial(cell)`. Optuna's
`ask()` pops `WAITING` enqueued trials before invoking the sampler,
so TPE's internal random startup is bypassed. Enqueued trials still
complete as normal `COMPLETE` observations that feed TPE's KDE —
identical effect to TPE's own startup, but guaranteed unique.

The enqueue loop uses three exclusion sets unioned together
(`seen | already_enqueued | new_enqueued`) to avoid self-collision.
The critical invariant: enqueued cells are **never** added to `seen`
until the corresponding trial actually completes. Otherwise `ask()`
would pop the WAITING trial, the next `key in seen` check would be
True, and the collision branch would fire on every enqueued startup
trial.

## Pruner choice

The active pruner is `TwoLevelPruner` ([pruners.py](pruners.py)), a
step-scheduled composition of two stock Optuna pruners:

```python
TwoLevelPruner(n_startup_trials=cfg.n_startup_trials)
# steps 3-4 : PercentilePruner(percentile=75)  # keep top 75% (gentle)
# steps 5+  : MedianPruner()                   # keep top 50% (standard)
```

`n_startup_trials` matches TPE's warmup so no pruning fires during the
random-startup phase. The early phase (steps 3-4) uses a gentler 25%
bottom-quartile cut because the running median over only 3-4 reported
intermediate values is a noisy estimator; with this gate only the
obviously hopeless trials are killed. From step 5 the running median
is stable enough for the standard 50% gate. This schedule addresses an
over-pruning failure observed on heterophilic datasets (questions,
minesweeper, tolokers) where a single `MedianPruner` killed nearly
every post-startup trial.

The pruner is **orthogonal to the collision branch** \u2014 collisions are
always reported as PRUNED (with `user_attr["collision"]=True`) and
never touch the pruner. The pruner only acts on real intermediate
values reported during training.

Real (non-collision) pruned trials advance the plateau counter once
`n_done > cfg.initial`, since a pruned trial cannot improve the
running best.

## Plateau stop ([plateau.py](plateau.py), [tune.py](tune.py))

Three explicit knobs: `n_startup_trials`, `patience`, `threshold`.
`initial` and `cap` are derived from `n_startup_trials`. Optional
`relative=True` interprets `threshold` as a fractional improvement
(needed for unbounded validation loss).

```python
@dataclass(frozen=True)
class PlateauConfig:
    n_startup_trials: int = 50
    patience: int         = 50
    threshold: float      = 0.0005
    relative: bool        = False
    eps: float            = 1e-12

    @property
    def initial(self) -> int:   return self.n_startup_trials * 2   # 100
    @property
    def cap(self)     -> int:   return self.n_startup_trials * 10  # 500
```

With defaults: TPE warms up for 50 trials; plateau checking begins
after `initial = 100` finished budget-counted trials; the loop stops
after `patience = 50` consecutive non-improving budget-counted trials;
the hard `cap = 500` is the safety net. The `* 2` multiplier lets
plateau-stop fire earlier — pruned trials beyond `initial` also advance
the patience counter, since a pruned trial cannot improve the running
best.

For each completed trial after `initial`, the running best is updated
only if `value` improves by at least `threshold` (sign-aware via the
study direction; absolute delta when `relative=False`, else
`gain / (|best| + eps)`); otherwise a per-trial `patience_counter`
increments. When `patience_counter >= cfg.patience`, the loop stops
with `stopped_by == "plateau"`. `stopped_by` is one of `"plateau"`,
`"cap"`, or `"budget"`.

### Homogeneous vs heterogeneous callers

| | Homogeneous (`homo.sweep` → gcn/gat/sage) | Heterogeneous (`hetero.sweep`) |
|---|---|---|
| `objective_key` | `"best_val_metric"` (default) | `"best_val_loss"` |
| `direction` | `spec.score_direction` (`"maximize"`) | `"minimize"` |
| `PlateauConfig.threshold` | `0.0005` absolute | `0.005` relative |
| `PlateauConfig.relative` | `False` | `True` |

The harness itself stays generic: `tune(..., objective_key=..., direction=..., cfg=...)`.
See [homo/README.md](../homo/README.md) and [hetero/README.md](../hetero/README.md)
for the CLI wiring.

## Storage and resume ([storage.py](storage.py))

`make_storage(storage_dir, dataset)` creates one Optuna `JournalStorage`
per dataset:

```text
<storage_dir>/<dataset>.log
```

It uses `JournalFileBackend` with a Windows-safe `JournalFileOpenLock`.
`run_adaptive_study()` calls
`optuna.create_study(..., load_if_exists=True)`, so rerunning the same
`(dataset, storage_dir)` resumes the study. **The backend has no
`close()` method in Optuna 4.x; callers do not need to (and cannot)
release it manually.**

The adaptive loop also writes an append-only JSONL trial log:

```text
<jsonl_dir>/<dataset>.jsonl
```

Per-row schema:

| state | fields |
|---|---|
| completed | `trial_number`, `params`, `value`, `n_nan_seeds` |
| pruned    | `trial_number`, `params`, `value: null`, `pruned: true`, `best_intermediate`, `pruned_at_step`, `n_nan_seeds` |
| failed    | `trial_number`, `params`, `value: null`, `failed: true`, `error` |

Collisions are not logged to JSONL (they consume no budget).

The outer loop also persists adaptive counters as study-level user
attributes, so plateau state survives a crash mid-run:

* `study.user_attrs["patience_counter"]` — current plateau counter
* `study.user_attrs["n_collisions"]` — cumulative collision count
* `study.user_attrs["phase_a_done"]` — set to the terminal `stopped_by`
  reason once the loop exits. On resume, the loop short-circuits
  immediately if this attribute is present.

## Phase-A vs Phase-B allocation ([objective.py](objective.py))

```python
phase_a_runs(spec, n_runs=10)   # inner-loop seeds per Phase-A trial
phase_b_runs(spec, n_runs=30)   # re-evaluation runs per top-k entry
```

| `spec.num_splits` | Phase-A policy | Phase-B policy |
|---|---|---|
| `1` (Planetoid) | vary `model_seed` 0..n-1 on `split_idx=0` | vary `model_seed` 0..n_runs-1 on `split_idx=0` |
| `>= n_runs` | vary `split_idx` 0..n-1 with `model_seed=0` | spread `n_runs` across splits with remainder via `divmod` |
| otherwise | multiplex `(i % S, i // S)` | spread via `divmod` (multi-seed per split) |

Phase-A epoch budget:

```python
max_epochs_a = ceil(spec.max_epochs * epoch_frac)   # default epoch_frac = 0.5
patience_a   = spec.patience                        # NOT halved
```

Phase-B (executed by [gcn/phase_b.py](../../../../gcn/phase_b.py)) uses
the full `spec.max_epochs` and `spec.patience`. It sorts the persisted
Phase-A study by `spec.score_direction`, re-runs the top `--top-k`
trials (default `10`) with `phase_b_runs(spec, n_runs=--n-runs)`
(default `30`), and writes per-trial mean/std/median CSV plus a global
appended `summary.csv`. It refuses to run if Phase-A flagged `has_nan`
unless `--force` is supplied.

## NaN handling ([objective.py](objective.py))

Per-seed: if `run_fn` returns `status == "nan"` or
`not np.isfinite(best_val_metric)`, the seed is skipped and `n_nan`
increments. The trial sets `trial.user_attrs["n_nan_seeds"]` and
`["has_nan_seeds"]`. On the first NaN seed of the study,
`study.user_attrs["has_nan"]` is set to `True` so the flag is
persisted incrementally and survives a crash. If all seeds are NaN,
the objective raises `optuna.TrialPruned("all seeds NaN")`;
`run_adaptive_study()` catches it, tells Optuna `PRUNED`, increments
the budget counter (one non-collision trial consumed), and appends a
pruned JSONL row.

## `run_fn` contract

```python
from typing import Any, Callable

RunFn = Callable[..., dict[str, Any]]

def run_fn(
    dataset: str,
    split_idx: int,
    model_seed: int,
    hparams_dict: dict[str, Any],
    *,
    data_root: str,
    device: str,
) -> dict[str, Any]:
    ...
    return {"best_val_metric": float, "status": str, ...}
```

`hparams_dict` contains whatever keys the injected `Space.suggest`
returns, plus two injected dataset budgets:

```python
{
    **space.suggest(trial),    # caller-defined axes
    "max_epochs": int,         # injected (Phase-A: scaled; Phase-B: full)
    "patience":   int,         # injected (= spec.patience)
}
```

For the canonical GCN space the model-specific keys are
`num_layers`, `hidden_dim`, `dropout`, `lr`, `weight_decay`. A
different model can pick a different set of axes; the tuning package
neither knows nor cares.

Only `status == "nan"` has special meaning in the objective; non-finite
`best_val_metric` values are also treated as NaN seeds. Any extra keys
returned by `run_fn` (e.g. `test_at_best_val`, wall-clock metrics) are
passed through untouched and remain available to Phase-B consumers.

## Dependency-injection example

From [gcn/sweep_optuna.py](../../../../gcn/sweep_optuna.py):

```python
from pathlib import Path
from typing import Any

from gnn_bench.tuning import PlateauConfig, tune
from gcn.search_space import gcn_space
from gcn.train import HParams, run_one


def _gcn_run_fn(
    dataset: str,
    split_idx: int,
    model_seed: int,
    hparams_dict: dict[str, Any],
    *,
    data_root: str,
    device: str,
) -> dict[str, Any]:
    hp = HParams.from_dict(hparams_dict)
    return run_one(
        dataset, split_idx, model_seed, hp,
        data_root=data_root, device=device,
    )


summary = tune(
    "cora",
    space=gcn_space(),
    run_fn=_gcn_run_fn,
    storage_dir=Path("gcn/optuna_runs"),
    jsonl_dir=Path("gcn/optuna_runs/jsonl"),
    data_root="./data",
    device="cuda",
    n_seeds=10,
    cfg=PlateauConfig(n_startup_trials=50, patience=50, threshold=0.0005),
    sampler_seed=0,
    epoch_frac=0.5,
)
```

The same injection pattern works for any model whose trainer can
return a dict with the chosen `objective_key` and `status`, paired with
any `Space` describing its grid.

Heterogeneous packages do not call `tune` directly from each file;
they go through [`hetero.sweep.phase_a_main`](../hetero/sweep.py), which
sets:

```python
cfg = PlateauConfig(
    n_startup_trials=startup,
    patience=patience,
    threshold=0.005,
    relative=True,
)
tune(
    ...,
    objective_key="best_val_loss",
    direction="minimize",
    cfg=cfg,
)
```

So `run_fn` for HGB models must expose `best_val_loss` (see
[`run_hetero_training`](../hetero/train.py)).

## Summary dict returned by `run_adaptive_study` / `tune`

```python
{
    "dataset":      str,
    "n_trials":     int,    # budget-counted finished trials this run (COMPLETE + non-collision PRUNED + non-collision FAIL)
    "n_completed":  int,
    "n_pruned":     int,    # all PRUNED trials in the study (includes collision-tagged)
    "n_failed":     int,
    "n_collisions": int,    # cells re-proposed by TPE and rerouted (not counted in n_trials)
    "stopped_by":   "plateau" | "cap" | "budget",
    "best_value":   float | None,
    "best_params":  dict  | None,
    "has_nan":      bool,
    "direction":    "maximize" | "minimize",
}
```

`best_value` and `best_params` are `None` only when there are no
completed trials with a finite value.

## Reference CLIs

Phase-A GCN sweep:

```powershell
python -m gcn.sweep_optuna --dataset cora --device cuda
```

Phase-B GCN re-evaluation:

```powershell
python -m gcn.phase_b --dataset cora --device cuda
```

[gcn/sweep_optuna.py](../../../../gcn/sweep_optuna.py) is the reference
Phase-A driver for `run_adaptive_study()`.
[gcn/phase_b.py](../../../../gcn/phase_b.py) is the reference consumer
of the saved Phase-A study for full-budget top-k re-evaluation.
