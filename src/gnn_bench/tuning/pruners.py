"""Custom Optuna pruners.

`TwoLevelPruner` is a step-scheduled composition of two stock pruners:

* steps 3-4 (``early`` phase): :class:`optuna.pruners.PercentilePruner` with
  ``percentile=75.0``. In Optuna's convention this means *keep* the top 75%
  and prune the bottom 25% -- a gentler gate than the median (which is
  equivalent to ``percentile=50``, keep top 50%). With only 3-4 seeds
  reported, the running median is a noisy estimator of the cell's true
  10-seed median (heterophilic datasets routinely show variance >=0.05
  here). The gentler gate kills only the obviously hopeless quartile and
  lets the noisy middle survive to gather more evidence.

* steps 5+ (``late`` phase): :class:`optuna.pruners.MedianPruner`. The
  running median over 5+ seeds is much more stable, so the standard
  median gate (equivalent to ``percentile=50``) is defensible.

This addresses an over-aggressive-pruning failure observed on heterophilic
datasets (questions, minesweeper, tolokers) where ``MedianPruner`` with
``n_warmup_steps=3`` was killing ~100% of post-startup trials, distorting
the search.

Both sub-pruners share the same ``n_startup_trials`` so they activate
together once the study has enough completed-trial history to compare
against.

Note on Optuna semantics: ``PercentilePruner(percentile=p)`` keeps trials
whose best intermediate is in the top ``p%``; smaller ``p`` is therefore
*harsher*. We use ``p=75`` for the gentle early phase.
"""
from __future__ import annotations

from optuna.pruners import BasePruner, MedianPruner, PercentilePruner
from optuna.study import Study
from optuna.trial import FrozenTrial


class TwoLevelPruner(BasePruner):
    """Step-scheduled two-level pruner (Percentile@25 -> Median)."""

    def __init__(
        self,
        *,
        n_startup_trials: int = 50,
        early_warmup_steps: int = 3,
        late_warmup_steps: int = 5,
        switch_step: int = 5,
        early_percentile: float = 75.0,
    ) -> None:
        self.switch_step = switch_step
        self.early = PercentilePruner(
            percentile=early_percentile,
            n_startup_trials=n_startup_trials,
            n_warmup_steps=early_warmup_steps,
        )
        self.late = MedianPruner(
            n_startup_trials=n_startup_trials,
            n_warmup_steps=late_warmup_steps,
        )

    def prune(self, study: Study, trial: FrozenTrial) -> bool:
        step = max(trial.intermediate_values.keys(), default=0)
        pruner = self.late if step >= self.switch_step else self.early
        return pruner.prune(study, trial)
