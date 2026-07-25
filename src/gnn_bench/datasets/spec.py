"""DatasetSpec: declarative metadata for each registered dataset.

A spec describes WHAT a dataset is (semantics) and HOW to load it
(operational transforms). Model/trainer concerns live elsewhere.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SCHEMA_VERSION = 1

Family = Literal[
    "planetoid",
    "amazon",
    "coauthor",
    "webkb",
    "actor",
    "heterophilous",
    "platonov_filtered",
    "hgb",              # heterogeneous HGB node-classification (DBLP/ACM/IMDB/Freebase)
]
SplitPolicy = Literal[
    "fixed",            # one canonical split baked into the dataset
    "predefined_10",    # masks stored as [N, 10]
    "random_shchur",    # generated on the fly: 20/30/rest per class
    "hgb_author",       # author train/test fixed; val carved from train per seed
]
Metric = Literal["accuracy", "roc_auc_binary", "macro_f1", "micro_f1"]
LabelKind = Literal["binary", "multiclass", "multilabel"]
LossKind = Literal["cross_entropy", "bce_logits"]
FeatureTransform = Literal["none", "row_normalize", "standardize_per_split"]
EdgeTransform = Literal["none", "to_undirected"]
ScoreDirection = Literal["maximize", "minimize"]


@dataclass(frozen=True)
class DatasetSpec:
    """Frozen metadata for one registered dataset.

    Fields are split into:
      * identity:   name, family
      * splits:     split_policy, num_splits, train_per_class, val_per_class
      * task:       metric, label_kind, loss_kind, num_classes, out_dim
      * budgets:    max_epochs, patience, score_direction
      * transforms: feature_transform, edge_transform
      * hetero:     target_type, multi_label, metrics, val_fraction (HGB only)
    """
    name: str
    family: Family
    split_policy: SplitPolicy
    num_splits: int
    metric: Metric
    label_kind: LabelKind
    loss_kind: LossKind
    num_classes: int
    out_dim: int
    max_epochs: int
    patience: int
    score_direction: ScoreDirection
    feature_transform: FeatureTransform = "none"
    edge_transform: EdgeTransform = "none"
    train_per_class: int | None = None
    val_per_class: int | None = None
    # --- heterogeneous (HGB) extras; ignored by homogeneous families ---
    target_type: str | None = None         # node type that carries labels
    multi_label: bool = False              # IMDB: y is [N, C] 0/1
    metrics: tuple[Metric, ...] = ()       # full reporting set; () -> (metric,)
    val_fraction: float = 0.2              # val carved from train (hgb_author)

    @property
    def report_metrics(self) -> tuple[Metric, ...]:
        """All metrics to compute/report; defaults to the single primary."""
        return self.metrics if self.metrics else (self.metric,)
