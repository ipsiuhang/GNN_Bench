"""Trial run allocation and the median-aggregated objective closure.

The objective is generic over `run_fn`: pass any callable with signature
``run_fn(dataset, split_idx, model_seed, hparams_dict, *, max_epochs,
patience, data_root, device) -> dict`` that returns at least
``{"best_val_metric": float, "status": str}``.
"""
from __future__ import annotations

from typing import Any, Callable, Protocol

import numpy as np
import optuna

from .space import Space


class _Spec(Protocol):
    """Structural type matching `gnn_bench.datasets.spec.DatasetSpec`."""
    num_splits: int
    score_direction: str
    max_epochs: int
    patience: int


def phase_a_runs(spec: _Spec, n_runs: int = 10) -> list[tuple[int, int]]:
    """Return ``[(split_idx, model_seed), ...]`` allocation for Phase-A.

    Policy:
      * If ``spec.num_splits == 1`` (Planetoid): vary `model_seed` 0..n_runs-1
        on `split_idx=0`.
      * If ``spec.num_splits >= n_runs``: vary `split_idx` 0..n_runs-1
        with `model_seed=0` (one seed per canonical split).
      * Otherwise: multiplex (split_idx = i % S, model_seed = i // S).
    """
    if spec.num_splits == 1:
        return [(0, s) for s in range(n_runs)]
    if spec.num_splits >= n_runs:
        return [(s, 0) for s in range(n_runs)]
    return [(i % spec.num_splits, i // spec.num_splits) for i in range(n_runs)]


def phase_b_runs(spec: _Spec, n_runs: int = 30) -> list[tuple[int, int]]:
    """Return ``[(split_idx, model_seed), ...]`` allocation for Phase-B
    (re-evaluation of top-10 hparam configs with more runs for tighter
    confidence intervals)."""
    if spec.num_splits == 1:
        return [(0, s) for s in range(n_runs)]
    # Spread n_runs across the canonical splits.
    per_split, rem = divmod(n_runs, spec.num_splits)
    out: list[tuple[int, int]] = []
    for s in range(spec.num_splits):
        k = per_split + (1 if s < rem else 0)
        for m in range(k):
            out.append((s, m))
    return out


# ---------------------------------------------------------------------------
# Objective factory
# ---------------------------------------------------------------------------

RunFn = Callable[..., dict[str, Any]]


def build_objective(
    *,
    dataset: str,
    spec: _Spec,
    space: Space,
    runs: list[tuple[int, int]],
    max_epochs: int,
    patience: int,
    data_root: str,
    device: str,
    study: optuna.Study,
    run_fn: RunFn,
    objective_key: str = "best_val_metric",
) -> Callable[[optuna.Trial], float]:
    """Return a closure ``objective(trial) -> float``.

    Behavior:
        * Samples hparams from ``space.suggest(trial)``.
        * Runs each (split_idx, model_seed) in ``runs`` via ``run_fn``.
        * On NaN/non-finite seeds: continues (does not break), accumulates
          ``n_nan_seeds``; if any NaN occurs, sets
          ``study.user_attrs['has_nan'] = True`` incrementally so the flag
          survives a crash.
        * Returns ``float(np.median(values))`` of ``res[objective_key]``.
        * Raises ``optuna.TrialPruned`` if ALL seeds were NaN.

    Args:
        objective_key: which key of ``run_fn``'s result dict to optimise.
            Defaults to ``"best_val_metric"`` (maximise accuracy/F1). The
            heterogeneous sweeps pass ``"best_val_loss"`` to optimise (and
            prune on) validation loss instead, paired with a ``minimize``
            study direction.
    """

    def objective(trial: optuna.Trial) -> float:
        hp = space.suggest(trial)
        hp_dict = {
            **hp,
            "max_epochs": int(max_epochs),
            "patience": int(patience),
        }
        values: list[float] = []
        n_nan = 0
        for step_idx, (split_idx, model_seed) in enumerate(runs, start=1):
            res = run_fn(
                dataset, split_idx, model_seed, hp_dict,
                data_root=data_root, device=device,
            )
            v = res.get(objective_key, float("nan"))
            status = res.get("status", "")
            if status == "nan" or not np.isfinite(v):
                n_nan += 1
                continue
            values.append(float(v))

            # Report rolling median to the pruner; allow early-stop.
            trial.report(float(np.median(values)), step=step_idx)
            if trial.should_prune():
                trial.set_user_attr("n_nan_seeds", n_nan)
                trial.set_user_attr("has_nan_seeds", n_nan > 0)
                if n_nan > 0 and not study.user_attrs.get("has_nan", False):
                    study.set_user_attr("has_nan", True)
                raise optuna.TrialPruned(
                    f"median-pruned at step {step_idx}"
                )

        trial.set_user_attr("n_nan_seeds", n_nan)
        trial.set_user_attr("has_nan_seeds", n_nan > 0)
        if n_nan > 0 and not study.user_attrs.get("has_nan", False):
            study.set_user_attr("has_nan", True)

        if not values:
            raise optuna.TrialPruned("all seeds NaN")
        return float(np.median(values))

    return objective
