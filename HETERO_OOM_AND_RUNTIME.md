# Hetero GNN — OOM & Runtime Expectations

Profiled exhaustively on **RTX 4090 (24 GB)** via `tools/profile_hetero.py`
over the full structural grid for every model × HGB dataset (576 cells total).
Regenerate the summary tables with `python tools/_agg_oom.py`; raw data is in
[tools/oom_map.csv](tools/oom_map.csv).

> **Launched configuration.** The production sweep runs **hgcn, hgat, rgcn,
> shgn** on **acm, dblp, imdb** only. **HAN** (model) and **freebase** (dataset)
> are excluded — see the "Excluded" section below. Freebase rows are kept in the
> tables for reference (they motivated the decision) but are **not** swept.

## Method / assumptions
- Epoch budget matches the **HGB authors** (Lv et al. 2021, Simple-HGN /
  GCN/GAT/RGAT baselines): `epoch=300, patience=30` (early-stop on val_loss).
  Registry specs use `max_epochs=300, patience=30`. **Phase B** (reported
  numbers) runs the full 300/30 → identical to the published protocol;
  **Phase A** (HPO search, `epoch_frac=0.5`) runs 150 epochs as a cheap ranking
  proxy. Seeds: 10 (Phase A) / 30 (Phase B) — more than the authors' 5 runs.
- Allocator capped at **0.92** of VRAM (`set_per_process_memory_fraction`) so an
  over-budget config raises a **clean `OutOfMemoryError`** instead of silently
  spilling to system RAM over PCIe (Windows WDDM behaviour, ~10–25× slowdown).
  This cap is wired into `gnn_bench/hetero/train.py::load_hetero_context`
  (matches the homogeneous `gat`/`sage` trainers).
- **Phase-A search space & trial budget (trimmed).** Each model's HPO grid is a
  trimmed version of the homogeneous GCN base —
  `num_layers(3) × hidden_dim(3) × dropout(4) × lr(4) × weight_decay(3) = 432`
  cells — plus model-specific axes: **hgcn 432**, **hgat 864** (+heads), **rgcn
  1296** (+num_bases), **shgn 1728** (+heads +edge_emb_dim; `beta` fixed at the
  Simple-HGN default 0.05). The grid was trimmed from the full 960-base by
  dropping four low-value extremes: `num_layers=4` (over-smoothing past 2-3
  layers), `hidden_dim=512` (heaviest width), `dropout=0.9`, and
  `weight_decay=1e-2`. `lr`
  keeps all four values — `1e-5` is retained by choice despite being the
  slowest-converging (it forces some trials to the full epoch budget), accepting
  that runtime cost for fuller lr coverage. The shared base lives in
  [src/gnn_bench/hetero/search_base.py](src/gnn_bench/hetero/search_base.py)
  (`BASE_AXES` / `hetero_space()`). The adaptive TPE sampler samples up
  to a hard cap of **500 trials** per (model, dataset), with plateau-stop ending
  early (after ≥100 trials) once val-loss stops improving by >0.5% for 50
  consecutive trials. **Expect ~100–250 trials per (model, dataset)** in practice.
- `trial_est_min` = wall-time for one **Phase-A** trial at the *full* 150 epochs
  × 10 seeds — the **worst case per trial**. `lr=1e-5` trials run the full
  budget; higher-lr trials early-stop and run ≈0.4–0.6× this (measured live:
  hgcn·dblp ~45 s/trial vs. a 1.9 min full-epoch average). The
  `full-grid (GPU-h)` column in the summary table is a **memory-frontier
  artefact, NOT the sweep cost** (one pass over the 12–48 structural cells; the
  real sweep runs 100–250 trials over the 432–1728 cell space). Phase B
  re-evaluates the top-k configs (default 10, set via `--top-k`) at 300 epochs
  × 30 seeds.
- In the tuner, OOM cells are **skipped** (`tune.py`): told `PRUNED` + tagged
  `oom=True`, excluded from the cap/plateau budget, and logged to the JSONL as
  the authoritative "not attempted (infeasible)" record. TPE steers away from
  them automatically.

## Excluded — HAN (model) and freebase (dataset)

**HAN — excluded (not launched).** Its canonical-metapath densification makes
it infeasible on most HGB graphs:
- **dblp 0/24, acm 0/24** feasible — even the smallest cell (L1/h64/heads4)
  needs 27.8 GB (dblp) / 41.9 GB (acm) from metapath edge densification.
- **freebase** — unsupported (hard `ValueError`).
- **imdb 16/24** — the only dataset where HAN fits at all.

**freebase — dropped (not launched).** Freebase is the runtime *and* memory
outlier: it is featureless, so the loader builds a sparse one-hot identity that
inflates activations (driving most of the OOM cells) and makes every trial slow
(rgcn·freebase ≈ 20 min/trial average, up to 38.5 min — a full freebase sweep
would run multiple days on its own; see the runtime section). We therefore
report **3 of 4 HGB datasets (acm, dblp, imdb)**. It stays runnable on demand
via `--datasets freebase`. Excluding freebase also removes most of the OOM
frontier: **rgcn no longer OOMs at all** on the launched datasets.

## Models that are launched (hgcn, hgat, rgcn, shgn) — on acm, dblp, imdb

### Per (model, dataset) summary
`ok` = feasible · `oom` = expected SKIP · `blk` = blocked/unsupported

| model | dataset  | cells | ok | oom | maxtrial (min) | max peak (GB) | full-grid (GPU-h) |
|-------|----------|------:|---:|----:|---------------:|--------------:|------------------:|
| hgcn  | acm      | 12 | 12 |  0 |  4.5 |  2.6 | 0.43 |
| hgcn  | dblp     | 12 | 12 |  0 |  6.0 |  1.9 | 0.39 |
| hgcn  | imdb     | 12 | 12 |  0 |  1.8 |  1.1 | 0.19 |
| rgcn  | acm      | 36 | 36 |  0 |  5.2 |  2.1 | 1.65 |
| rgcn  | dblp     | 36 | 36 |  0 |  5.1 |  2.3 | 1.45 |
| rgcn  | imdb     | 36 | 36 |  0 |  3.9 |  1.8 | 1.26 |
| hgat  | acm      | 24 | 17 |  7 | 12.3 | 17.4 | 1.32 |
| hgat  | dblp     | 24 | 22 |  2 | 13.7 | 17.1 | 1.79 |
| hgat  | imdb     | 24 | 24 |  0 | 15.4 | 12.9 | 1.40 |
| shgn  | acm      | 48 | 26 | 22 | 29.3 | 21.3 | 3.19 |
| shgn  | dblp     | 48 | 34 | 14 | 18.7 | 20.7 | 3.97 |
| shgn  | imdb     | 48 | 44 |  4 | 17.3 | 17.3 | 4.35 |

Note: the `cells`/`oom` counts are over the **structural** OOM grid (hidden ×
layers × model-specific axes); the dropout/lr/weight_decay axes do not affect
memory, so the trim leaves the OOM frontier unchanged.

**freebase (profiled for reference — NOT launched):**

| model | dataset  | cells | ok | oom | maxtrial (min) | max peak (GB) |
|-------|----------|------:|---:|----:|---------------:|--------------:|
| hgcn  | freebase | 12 | 12 |  0 | 15.7 |  8.4 |
| rgcn  | freebase | 36 | 24 | 12 | 38.5 | 20.5 |
| hgat  | freebase | 24 | 13 | 11 | 21.4 | 18.8 |
| shgn  | freebase | 48 | 16 | 32 | 21.4 | 18.4 |

### Expected to SKIP (OOM) — on the launched datasets (acm/dblp/imdb)
- **hgcn** — never OOMs (peak ≤ 2.6 GB on the launched set). Fully safe.
- **rgcn** — **0 OOM** on acm/dblp/imdb (all its OOM cells were freebase-only,
  now dropped). Fully safe on the launched set.
- **hgat** — safe on **imdb** (0 OOM). OOMs on **acm** (7/24) and **dblp**
  (2/24): per-edge attention activations `[E, heads, hidden]` — `heads=8 ×
  hidden=512` is the binding corner.
- **shgn** — the **heaviest** model; OOMs on every launched dataset: **acm**
  22/48, **dblp** 14/48, **imdb** 4/48. Edge-type embeddings + attention + depth
  (`L4`, `h256`, `eb64`) stack additively.

(Freebase — not launched — had by far the most OOM cells; see the reference
table above.)

### Expected to take LONGER (slowest feasible cells, launched datasets)
All comfortably within budget on a 4090, but notably slower per trial:

| model · dataset | slowest trial (min) | peak (GB) | heavy corner |
|-----------------|--------------------:|----------:|--------------|
| shgn · acm  | **29.3** | 21.1 | deep + 8 heads (`L4 h64 heads8 eb32`) |
| shgn · dblp | 18.7     | 20.7 | deep + wide + edge-emb |
| shgn · imdb | 17.3     | 17.3 | wide + heads |
| hgat · imdb | 15.4     | 12.9 | `hidden=512 × heads=8` |
| hgat · dblp | 13.7     | 17.1 | `hidden=512` |
| hgat · acm  | 12.3     | 17.4 | `hidden=512` |

### Sweep-time at the real trial budget
The Phase-A sweep samples **~100–250 trials per (model, dataset)** (plateau-stop
≥100, hard cap 500; the trimmed 432–1728 cell grids converge toward the low
end). Per-(model, dataset) cost = `per-trial-time × #trials`. Using the
feasible-cell **average** trial time (a good proxy for the typical sampled
config) and the **worst** feasible cell (full-epoch ceiling):

| model · dataset | worst trial | avg trial | realistic |
|-----------------|------------:|----------:|----------:|
| shgn · acm  | 29.3 min | 7.4 min | ~9 h |
| shgn · dblp | 18.7 min | 7.0 min | ~9 h |
| shgn · imdb | 17.3 min | 5.9 min | ~7 h |
| hgat · dblp | 13.7 min | 4.9 min | ~6 h |
| hgat · acm  | 12.3 min | 4.7 min | ~6 h |
| hgat · imdb | 15.4 min | 3.5 min | ~4 h |
| rgcn · acm  | 5.2 min  | 2.7 min | ~3 h |
| rgcn · dblp | 5.1 min  | 2.4 min | ~3 h |
| rgcn · imdb | 3.9 min  | 2.1 min | ~3 h |
| hgcn · acm  | 4.5 min  | 2.1 min | ~3 h |
| hgcn · dblp | 6.0 min  | 1.9 min | ~2 h |
| hgcn · imdb | 1.8 min  | 0.9 min | ~1 h |

(*realistic* ≈ avg trial × ~150 trials × ~0.5 early-stop factor.) Per-model
totals across the 3 datasets: **hgcn ≈ 6 h · rgcn ≈ 9 h · hgat ≈ 16 h · shgn
≈ 25 h**.

### Does anything take *days*?  No.
- **Slowest single trial:** shgn · acm `L4 h64 heads8` ≈ **29.3 min** (full 150
  epochs × 10 seeds). No cell approaches hour-scale per trial.
- **Heaviest model:** shgn ≈ **~1 day** total across its 3 datasets (realistic);
  hgcn is ~6 h.
- **Entire sweep** (4 models × 3 datasets) ≈ **~2–3 days serial** realistic, or
  ~6 days as a full-epoch worst-case upper bound. Dropping freebase removed the
  only multi-day region (rgcn·freebase ≈ 2.8 days on its own).

**Bottom line:** with freebase and HAN excluded and the grid trimmed, the sweep
is comfortably **sub-3-day** wall-clock on one 4090 — no single trial over ~30
min, and rgcn is OOM-free on every launched dataset. shgn is the long pole.

## Appendix — infeasible cells (auto-skipped, launched datasets only)

On the launched datasets (acm, dblp, imdb) only **hgat** and **shgn** have
infeasible cells (hgcn and rgcn are OOM-free there). All are `OutOfMemoryError`
at the 0.92×24 GB cap; the tuner records each as `PRUNED`+`oom` and excludes it
from the budget. The dropout/lr/weight_decay trim does not change these (memory
is set by hidden × layers × heads × edge-emb).

- **hgcn** — none.
- **rgcn** — none on the launched datasets (all rgcn OOM cells were freebase).
- **hgat**
  - dblp (2): L3/h512/heads8, L4/h512/heads8
  - acm (7): L2/h512/heads8, L3/h256/heads8, L3/h512/heads4, L3/h512/heads8, L4/h256/heads8, L4/h512/heads4, L4/h512/heads8
- **shgn**
  - dblp (14): L2/h512/heads8/eb32, L2/h512/heads8/eb64, L3/h256/heads8/eb32, L3/h256/heads8/eb64, L3/h512/heads4/eb32, L3/h512/heads4/eb64, L3/h512/heads8/eb32, L3/h512/heads8/eb64, L4/h256/heads8/eb32, L4/h256/heads8/eb64, L4/h512/heads4/eb32, L4/h512/heads4/eb64, L4/h512/heads8/eb32, L4/h512/heads8/eb64
  - acm (22): L2/h256/heads8/eb*, L2/h512/heads4/eb*, L2/h512/heads8/eb*, L3/h256/heads4/eb*, L3/h256/heads8/eb*, L3/h512/heads4/eb*, L3/h512/heads8/eb*, L4/h256/heads4/eb*, L4/h256/heads8/eb*, L4/h512/heads4/eb*, L4/h512/heads8/eb* (both eb32 & eb64)
  - imdb (4): L3/h512/heads8/eb32, L3/h512/heads8/eb64, L4/h512/heads8/eb32, L4/h512/heads8/eb64

Launched-set total: **49 infeasible cells** (hgat 9 + shgn 40). The full
machine-readable list (incl. freebase, for reference) is in
[tools/infeasible_cells.csv](tools/infeasible_cells.csv); regenerate with
`python tools/gen_infeasible_table.py`.

**OOM frontier (rule of thumb):** OOM is driven by *width × heads × depth*.
`hidden=512 + heads=8` is the universal danger corner. `hgcn` and `rgcn` (no
attention) never OOM on the launched datasets; only the attention models (hgat,
shgn) hit the cap, at the wide + many-head corners.

