"""Optuna-based hyperparameter tuning for the GNN benchmark.

Generic, model-agnostic harness. Callers inject a concrete
:class:`Space` describing their categorical grid (model-specific knobs
like ``num_layers`` / ``hidden_dim`` / ``heads`` live there, not here).
Model-specific glue (e.g. the GCN training closure and the GCN
search space) lives in ``gcn/`` and imports from this package.
Never the reverse.
"""
from .objective import build_objective, phase_a_runs, phase_b_runs
from .plateau import PlateauConfig
from .space import CategoricalGridSpace, Space
from .storage import make_storage
from .tune import run_adaptive_study, tune

__all__ = [
    "PlateauConfig",
    "Space", "CategoricalGridSpace",
    "make_storage",
    "build_objective", "phase_a_runs", "phase_b_runs",
    "run_adaptive_study", "tune",
]
