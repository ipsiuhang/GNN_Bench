# `gnn_bench.metrics`

## Purpose

Spec-driven **scorer** and **loss** factories. Trainers should not hard-code
task type (multiclass accuracy vs binary AUC vs multilabel F1). They read the
frozen `DatasetSpec` and ask this package for the matching callables.

```text
DatasetSpec.metric      →  get_metric(spec)  →  scorer(logits, y, mask) -> float
DatasetSpec.loss_kind   →  get_loss(spec)    →  nn.Module
```

## File map

| File | Role |
|---|---|
| [`scorer.py`](scorer.py) | `accuracy`, `roc_auc_binary`, F1 helpers, `get_metric` |
| [`loss.py`](loss.py) | `get_loss` → `CrossEntropyLoss` or `BCEWithLogitsLoss` |
| [`__init__.py`](__init__.py) | public re-exports |

## Public API

```python
from gnn_bench.metrics import get_metric, get_loss, accuracy, roc_auc_binary
# or: from gnn_bench import get_metric, get_loss
```

### `get_metric(spec) -> Scorer`

Returns a callable:

```python
Scorer = Callable[[Tensor, Tensor, Tensor], float]
# scorer(logits, y, mask) -> float
```

Dispatch on `spec.metric`:

| `spec.metric` | Behaviour | Expected shapes | Typical datasets |
|---|---|---|---|
| `accuracy` | argmax over class dim; mean equality | logits `[N, C]`, y `[N]` long | Planetoid, Amazon, Coauthor, WebKB, Actor, most heterophilous multiclass |
| `roc_auc_binary` | `sigmoid(logits)` + sklearn ROC-AUC | logits `[N]` or `[N, 1]`, y float/binary | `questions`, `minesweeper`, `tolokers` |
| `micro_f1` | sklearn F1 `average="micro"` | see multi-label note | HGB primary metric |
| `macro_f1` | sklearn F1 `average="macro"` | see multi-label note | HGB secondary (via `spec.metrics`) |

**Multi-label** (`spec.multi_label=True`, currently `imdb`):

- logits and y are `[N, C]`
- predictions = `sigmoid(logits) > 0.5`

**Single-label F1** (other HGB datasets):

- logits `[N, C]`, y `[N]`
- predictions = `argmax`

### `get_loss(spec) -> nn.Module`

| `spec.loss_kind` | Module | Label dtype (after dataset transforms) |
|---|---|---|
| `cross_entropy` | `nn.CrossEntropyLoss()` | `y` long |
| `bce_logits` | `nn.BCEWithLogitsLoss()` | `y` float |

Unknown `metric` / `loss_kind` values raise `ValueError`.

## Scorer contract and NaN policy

- Empty `mask` (`mask.sum() == 0`) → `float("nan")`.
- `roc_auc_binary` with fewer than two classes present in `y[mask]` → `nan`
  (sklearn would otherwise raise).
- Scorers operate on the **masked subset only**; they do not move the full
  graph to CPU unless needed for sklearn.

The tuning harness treats non-finite objective values and
`status == "nan"` as NaN seeds (see [tuning README](../tuning/README.md)).

## How trainers use this

**Homogeneous** model packages call `get_metric(spec)` / `get_loss(spec)`
inside their own train loop and put the primary validation score in
`best_val_metric` for Phase-A (maximize).

**Heterogeneous** training ([`hetero/train.py`](../hetero/train.py)) always:

1. Uses `get_loss(spec)` for the optimised validation loss.
2. Builds micro/macro F1 scorers via the internal `_f1_scorer` helper
   (same logic as `get_metric` for F1 keys).
3. Returns both `best_val_loss` (Phase-A objective) and
   `best_val_metric` (micro-F1 snapshot at the best-val-loss epoch).

HGB specs declare `metric="micro_f1"` and
`metrics=("micro_f1", "macro_f1")` so reporting stays aligned with the
registry even though the Optuna study minimises loss.

## Relationship to `DatasetSpec`

| Spec field | Consumed here |
|---|---|
| `metric` | primary scorer key for `get_metric` |
| `loss_kind` | loss factory key |
| `multi_label` | F1 prediction path (threshold vs argmax) |
| `out_dim` | not read directly; must match model output / loss expectations |

Label **dtype** is applied earlier by
[`datasets/_transforms.py`](../datasets/_transforms.py) so the loss module
receives the right tensor type.
