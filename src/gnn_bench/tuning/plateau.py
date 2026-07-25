"""Plateau-stop configuration for the outer Optuna ask/tell loop.

A single knob (``n_startup_trials``) controls everything: ``initial`` and
``cap`` are derived as ``n_startup_trials * 2`` and ``n_startup_trials * 10``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PlateauConfig:
    """Adaptive plateau-stopping configuration.

    Attributes:
        n_startup_trials: TPE warmup phase length (random sampling).
        patience: number of consecutive non-improving trials needed to stop
            (counted only AFTER ``initial`` trials have been observed).
        threshold: minimum improvement of the running best required to reset
            the patience counter. Interpreted as an ABSOLUTE delta when
            ``relative`` is False (default; correct for bounded metrics like
            accuracy/F1 in [0, 1]), or as a FRACTIONAL improvement when
            ``relative`` is True (correct for unbounded validation loss,
            whose scale varies by dataset/model). E.g. ``threshold=0.005``
            with ``relative=True`` means "must beat best by >= 0.5%".
        relative: select absolute vs fractional improvement (see above).
        eps: small constant added to ``|best|`` in the fractional denominator
            to avoid division-by-zero when the best value is ~0.
    """
    n_startup_trials: int = 50
    patience: int = 50
    threshold: float = 0.0005
    relative: bool = False
    eps: float = 1e-12

    def is_improvement(self, best: float, value: float, direction: str) -> bool:
        """Return True iff ``value`` improves on ``best`` past ``threshold``.

        Direction-aware (``"maximize"`` / ``"minimize"``) and honours the
        absolute vs fractional (``relative``) threshold mode. An infinite
        ``best`` (the sentinel before any finite value is seen) always counts
        as improved so the first real trial seeds the plateau tracker.
        """
        if not math.isfinite(best):
            return math.isfinite(value)
        gain = (value - best) if direction == "maximize" else (best - value)
        if self.relative:
            return gain / (abs(best) + self.eps) >= self.threshold
        return gain >= self.threshold

    @property
    def initial(self) -> int:
        """Trials run before plateau checking begins (TPE warmup completed).

        Set to ``n_startup_trials * 2`` (was ``* 3``) so that plateau-stop
        can fire earlier. With pruning disabled, each trial runs full
        epochs, so an earlier stop trigger compensates for the loss of
        per-trial pruning savings.
        """
        return self.n_startup_trials * 2

    @property
    def cap(self) -> int:
        """Hard upper bound on total finished trials (safety net)."""
        return self.n_startup_trials * 10
