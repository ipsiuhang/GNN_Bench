"""DATASET_REGISTRY — declarative table of all 22 benchmark datasets
(18 homogeneous + 4 heterogeneous HGB).

Add new datasets by appending a DatasetSpec to _ENTRIES below. Canonical
names are lowercase, underscore-separated.

Dropped (with rationale):
  * chameleon, squirrel (Pei 2020 originals) — Platonov 2023 §3.1 showed the
    splits contain train/val/test duplicate-node leakage. Use the
    `*_filtered` variants instead.
  * wikics — unique 20-split protocol with separate `stopping_mask` and a
    SHARED test mask across folds, which complicates std calculations and
    early-stop handling. Homophilic coverage is already provided by
    Planetoid (3) + Amazon (2) + Coauthor (2).
"""
from __future__ import annotations

from .spec import DatasetSpec

_ENTRIES: tuple[DatasetSpec, ...] = (
    # ---- Homophilic: Planetoid (Yang 2016 fixed split) ------------------
    DatasetSpec(
        name="cora", family="planetoid", split_policy="fixed", num_splits=1,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=7, out_dim=7,
        max_epochs=200, patience=10, score_direction="maximize",
        feature_transform="row_normalize",
    ),
    DatasetSpec(
        name="citeseer", family="planetoid", split_policy="fixed", num_splits=1,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=6, out_dim=6,
        max_epochs=200, patience=10, score_direction="maximize",
        feature_transform="row_normalize",
    ),
    DatasetSpec(
        name="pubmed", family="planetoid", split_policy="fixed", num_splits=1,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=3, out_dim=3,
        max_epochs=200, patience=10, score_direction="maximize",
        feature_transform="row_normalize",
    ),
    # ---- Homophilic: Amazon (Shchur 2018 random) -----------------------
    DatasetSpec(
        name="computers", family="amazon", split_policy="random_shchur", num_splits=10,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=10, out_dim=10,
        max_epochs=200, patience=10, score_direction="maximize",
        train_per_class=20, val_per_class=30,
    ),
    DatasetSpec(
        name="photo", family="amazon", split_policy="random_shchur", num_splits=10,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=8, out_dim=8,
        max_epochs=200, patience=10, score_direction="maximize",
        train_per_class=20, val_per_class=30,
    ),
    # ---- Homophilic: Coauthor (Shchur 2018 random) ---------------------
    DatasetSpec(
        name="cs", family="coauthor", split_policy="random_shchur", num_splits=10,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=15, out_dim=15,
        max_epochs=200, patience=10, score_direction="maximize",
        train_per_class=20, val_per_class=30,
    ),
    DatasetSpec(
        name="physics", family="coauthor", split_policy="random_shchur", num_splits=10,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=5, out_dim=5,
        max_epochs=200, patience=10, score_direction="maximize",
        train_per_class=20, val_per_class=30,
    ),
    # ---- Heterophilic: WebKB (Pei 2020, 10 predefined splits) ----------
    DatasetSpec(
        name="texas", family="webkb", split_policy="predefined_10", num_splits=10,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=5, out_dim=5,
        max_epochs=200, patience=10, score_direction="maximize",
    ),
    DatasetSpec(
        name="wisconsin", family="webkb", split_policy="predefined_10", num_splits=10,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=5, out_dim=5,
        max_epochs=200, patience=10, score_direction="maximize",
    ),
    DatasetSpec(
        name="cornell", family="webkb", split_policy="predefined_10", num_splits=10,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=5, out_dim=5,
        max_epochs=200, patience=10, score_direction="maximize",
    ),
    # ---- Heterophilic: Actor (Pei 2020) --------------------------------
    DatasetSpec(
        name="actor", family="actor", split_policy="predefined_10", num_splits=10,
        metric="accuracy", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=5, out_dim=5,
        max_epochs=200, patience=10, score_direction="maximize",
    ),
    # ---- Heterophilic: Platonov 2023 filtered (custom .npz wrapper) ----
    # NOTE: we intentionally do NOT include the original `chameleon` and
    # `squirrel` from Pei 2020 / WikipediaNetwork. Platonov 2023 §3.1 showed
    # those splits contain duplicate-node leakage between train/val/test,
    # making any GCN number on them unreliable. Use the filtered versions.
    DatasetSpec(
        name="chameleon_filtered", family="platonov_filtered",
        split_policy="predefined_10", num_splits=10, metric="accuracy",
        label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=5, out_dim=5,
        max_epochs=1000, patience=100, score_direction="maximize",
        edge_transform="to_undirected", feature_transform="standardize_per_split",
    ),
    DatasetSpec(
        name="squirrel_filtered", family="platonov_filtered",
        split_policy="predefined_10", num_splits=10, metric="accuracy",
        label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=5, out_dim=5,
        max_epochs=1000, patience=100, score_direction="maximize",
        edge_transform="to_undirected", feature_transform="standardize_per_split",
    ),
    # ---- Heterophilic: HeterophilousGraphDataset (Platonov 2023) -------
    DatasetSpec(
        name="roman_empire", family="heterophilous", split_policy="predefined_10",
        num_splits=10, metric="accuracy", label_kind="multiclass",
        loss_kind="cross_entropy", num_classes=18, out_dim=18,
        max_epochs=1000, patience=100, score_direction="maximize",
        feature_transform="standardize_per_split",
    ),
    DatasetSpec(
        name="amazon_ratings", family="heterophilous", split_policy="predefined_10",
        num_splits=10, metric="accuracy", label_kind="multiclass",
        loss_kind="cross_entropy", num_classes=5, out_dim=5,
        max_epochs=1000, patience=100, score_direction="maximize",
        feature_transform="standardize_per_split",
    ),
    DatasetSpec(
        name="questions", family="heterophilous", split_policy="predefined_10",
        num_splits=10, metric="roc_auc_binary", label_kind="binary",
        loss_kind="bce_logits", num_classes=2, out_dim=1,
        max_epochs=1000, patience=100, score_direction="maximize",
        feature_transform="standardize_per_split",
    ),
    DatasetSpec(
        name="minesweeper", family="heterophilous", split_policy="predefined_10",
        num_splits=10, metric="roc_auc_binary", label_kind="binary",
        loss_kind="bce_logits", num_classes=2, out_dim=1,
        max_epochs=1000, patience=100, score_direction="maximize",
        feature_transform="standardize_per_split",
    ),
    DatasetSpec(
        name="tolokers", family="heterophilous",
        split_policy="predefined_10",
        num_splits=10, metric="roc_auc_binary", label_kind="binary",
        loss_kind="bce_logits", num_classes=2, out_dim=1,
        max_epochs=1000, patience=100, score_direction="maximize",
        feature_transform="standardize_per_split",
    ),
    # ---- Heterogeneous: HGB (Lv 2021, fixed author split) --------------
    # Node classification on the target node type only. PyG's HGBDataset
    # provides REAL author test labels (verified 2026-06-10, the "randomized"
    # docstring is stale), so we use its train/test masks directly and carve
    # val from train per seed. Features stay per-type on the HeteroData; the
    # HGB-style model applies a per-type linear projection. num_splits=1 (one
    # canonical author split) => tuning auto-runs 10 seeds (Phase A) / 30
    # seeds (Phase B). Primary metric micro_f1 (== accuracy for single-label);
    # macro_f1 also reported.
    DatasetSpec(
        name="dblp", family="hgb", split_policy="hgb_author", num_splits=1,
        metric="micro_f1", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=4, out_dim=4,
        max_epochs=300, patience=30, score_direction="maximize",
        target_type="author", metrics=("micro_f1", "macro_f1"),
    ),
    DatasetSpec(
        name="acm", family="hgb", split_policy="hgb_author", num_splits=1,
        metric="micro_f1", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=3, out_dim=3,
        max_epochs=300, patience=30, score_direction="maximize",
        target_type="paper", metrics=("micro_f1", "macro_f1"),
    ),
    DatasetSpec(
        name="imdb", family="hgb", split_policy="hgb_author", num_splits=1,
        metric="micro_f1", label_kind="multilabel", loss_kind="bce_logits",
        num_classes=5, out_dim=5,
        max_epochs=300, patience=30, score_direction="maximize",
        target_type="movie", multi_label=True, metrics=("micro_f1", "macro_f1"),
    ),
    DatasetSpec(
        name="freebase", family="hgb", split_policy="hgb_author", num_splits=1,
        metric="micro_f1", label_kind="multiclass", loss_kind="cross_entropy",
        num_classes=7, out_dim=7,
        max_epochs=300, patience=30, score_direction="maximize",
        target_type="book", metrics=("micro_f1", "macro_f1"),
    ),
)

DATASET_REGISTRY: dict[str, DatasetSpec] = {s.name: s for s in _ENTRIES}
assert len(DATASET_REGISTRY) == len(_ENTRIES), "duplicate canonical name"
assert len(DATASET_REGISTRY) == 22, f"expected 22 datasets, got {len(DATASET_REGISTRY)}"


def list_datasets(family: str | None = None) -> list[DatasetSpec]:
    """Return registered DatasetSpecs in registration order.

    If ``family`` is given (e.g. ``"hgb"``), restrict to that family — handy
    for family-scoped sweeps such as a heterogeneous-only run.
    """
    if family is None:
        return list(_ENTRIES)
    return [s for s in _ENTRIES if s.family == family]


def dataset_names(family: str | None = None) -> list[str]:
    """Return canonical dataset names, optionally restricted to one family."""
    return [s.name for s in list_datasets(family)]


def get_spec(name: str) -> DatasetSpec:
    """Look up a DatasetSpec by canonical (lowercase) name."""
    try:
        return DATASET_REGISTRY[name]
    except KeyError as e:
        raise KeyError(
            f"Unknown dataset {name!r}. Available: {sorted(DATASET_REGISTRY)}"
        ) from e
