"""Exhaustive memory/timing probe for the heterogeneous models on the HGB
datasets (DBLP / ACM / IMDB / Freebase).

For every (model, dataset, structural-cell) it runs a few real epochs through
the package's own ``run_one`` (the exact production path) and records:

    * status: ok | oom | blocked | error
    * per-epoch time (seconds) and estimated Phase-A trial time
      (per_epoch * phase_a_epochs * n_seeds)
    * peak CUDA memory (GB)

Memory + time depend ONLY on the structural axes (num_layers, hidden_dim,
heads, edge_emb_dim, num_bases) -- NOT on dropout / lr / weight_decay -- so a
single structural sweep characterises the whole grid. The resulting OOM list is
the authoritative set of cells to SKIP in the sweep (and to report as
"not attempted").

The allocator is capped (``--mem-frac``) so an over-budget cell raises a clean,
fast OOM instead of the slow Windows WDDM fallback that spills into system RAM.

Run (from GNN_Bench/, UTF-8 on Windows):
    $env:PYTHONUTF8=1; ../.venv/Scripts/python.exe -m tools.profile_hetero \
        --datasets dblp acm imdb freebase \
        --models hgcn hgat rgcn shgn han --epochs 3 --mem-frac 0.95
"""
from __future__ import annotations

import os

# Deterministic cuBLAS needs this set BEFORE the CUDA context is created
# (set_seed -> torch.use_deterministic_algorithms(True)). The per-model train
# modules set it on import, but the probe imports them lazily after CUDA is
# already live, so set it here at the very top to avoid spurious cuBLAS errors.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import itertools
import math
from pathlib import Path
from typing import Any, Callable

import torch

from gnn_bench.hetero.search_base import BASE_AXES

# Structural axes that actually drive memory / time.
BASE = dict(BASE_AXES)
HIDDEN = BASE["hidden_dim"]          # (64, 256, 512)
NUM_LAYERS = BASE["num_layers"]      # (1, 2, 3, 4)
HEADS = (4, 8)
EDGE_EMB = (32, 64)
NUM_BASES = (2, 4, 8)

# Fixed non-structural knobs (do not affect memory / per-epoch time). Kept
# minimal because each model's HParams.from_dict REJECTS unknown keys, so a
# global dict may only carry axes shared by every model.
FIXED = dict(dropout=0.5, lr=1e-3, weight_decay=1e-4)
# Per-model required-but-non-structural knobs (e.g. shgn's beta has no default).
# beta does not affect memory / per-epoch time, so any in-range value works.
MODEL_FIXED = {"shgn": {"beta": 0.05}}

# Phase-A budget for the trial-time estimate (spec.max_epochs=300,
# epoch_frac=0.5 -> 150; n_seeds=10).
PHASE_A_EPOCHS = 150
PHASE_A_SEEDS = 10

ALL_DATASETS = ("dblp", "acm", "imdb", "freebase")
ALL_MODELS = ("hgcn", "hgat", "rgcn", "shgn", "han")


def _run_one_for(model: str) -> Callable[..., dict[str, Any]]:
    if model == "hgcn":
        from hgcn.train import run_one
    elif model == "hgat":
        from hgat.train import run_one
    elif model == "rgcn":
        from rgcn.train import run_one
    elif model == "shgn":
        from shgn.train import run_one
    elif model == "han":
        from han.train import run_one
    else:
        raise ValueError(f"unknown model {model!r}")
    return run_one


def _structural_cells(model: str) -> list[dict[str, int]]:
    """Enumerate the structural grid cells for ``model``."""
    cells: list[dict[str, int]] = []
    if model == "hgcn":
        for nl, hd in itertools.product(NUM_LAYERS, HIDDEN):
            cells.append({"num_layers": nl, "hidden_dim": hd})
    elif model in ("hgat", "han"):
        for nl, hd, h in itertools.product(NUM_LAYERS, HIDDEN, HEADS):
            cells.append({"num_layers": nl, "hidden_dim": hd, "heads": h})
    elif model == "rgcn":
        for nl, hd, nb in itertools.product(NUM_LAYERS, HIDDEN, NUM_BASES):
            cells.append({"num_layers": nl, "hidden_dim": hd, "num_bases": nb})
    elif model == "shgn":
        for nl, hd, h, ee in itertools.product(NUM_LAYERS, HIDDEN, HEADS, EDGE_EMB):
            cells.append({"num_layers": nl, "hidden_dim": hd,
                          "heads": h, "edge_emb_dim": ee})
    else:
        raise ValueError(f"unknown model {model!r}")
    return cells


def _is_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        isinstance(exc, torch.cuda.OutOfMemoryError)
        or "out of memory" in msg
        or "cublas" in msg          # cublas internal errors are OOM-adjacent
        or "cudnn" in msg
    )


def _cell_str(cell: dict[str, int]) -> str:
    return " ".join(f"{k}={v}" for k, v in cell.items())


def profile_pair(
    model: str, dataset: str, data_root: str, device: torch.device, epochs: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cells = _structural_cells(model)
    run_one = _run_one_for(model)
    print(f"\n--- {model} x {dataset}: {len(cells)} structural cells ---",
          flush=True)
    for cell in cells:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        status = "ok"
        per_epoch = float("nan")
        peak_gb = float("nan")
        n_params = -1
        err = ""
        hp = {**cell, **FIXED, **MODEL_FIXED.get(model, {}),
              "max_epochs": epochs, "patience": epochs + 1}
        try:
            res = run_one(dataset, 0, 0, hp, data_root=data_root, device=device)
            n_epochs = max(int(res.get("epochs_run", epochs)), 1)
            per_epoch = float(res["elapsed_sec"]) / n_epochs
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            n_params = int(res.get("num_params", -1))
        except ValueError as exc:                       # e.g. HAN on freebase
            status = "blocked"
            err = str(exc).splitlines()[0][:60]
        except Exception as exc:                        # noqa: BLE001
            status = "oom" if _is_oom(exc) else "error"
            err = type(exc).__name__
            del exc
        finally:
            torch.cuda.empty_cache()

        trial_est = (per_epoch * PHASE_A_EPOCHS * PHASE_A_SEEDS
                     if math.isfinite(per_epoch) else float("nan"))
        cs = _cell_str(cell)
        if status == "ok":
            print(f"  [ok]    {cs:<48s} epoch={per_epoch:6.2f}s  "
                  f"peak={peak_gb:5.1f}GB  trial~={trial_est/60:6.1f}min  "
                  f"params={n_params/1e6:.1f}M", flush=True)
        else:
            tag = {"oom": "OOM", "blocked": "BLK", "error": "ERR"}[status]
            print(f"  [{tag}]   {cs:<48s} ({err})", flush=True)
        rows.append({
            "model": model, "dataset": dataset, **cell, "status": status,
            "per_epoch_s": round(per_epoch, 3) if math.isfinite(per_epoch) else "",
            "peak_gb": round(peak_gb, 2) if math.isfinite(peak_gb) else "",
            "trial_est_min": round(trial_est / 60, 1) if math.isfinite(trial_est) else "",
            "num_params": n_params,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="HGB hetero memory/timing probe.")
    ap.add_argument("--datasets", nargs="+", default=list(ALL_DATASETS))
    ap.add_argument("--models", nargs="+", default=list(ALL_MODELS))
    ap.add_argument("--epochs", type=int, default=3,
                    help="Epochs per cell (per-epoch time = elapsed / epochs).")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="tools/hetero_profile.csv")
    ap.add_argument("--mem-frac", type=float, default=0.95,
                    help="Cap the PyTorch caching allocator at this fraction of "
                         "GPU memory so over-budget cells raise a clean OOM "
                         "instead of the slow Windows sysmem fallback (spill).")
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and 0.0 < args.mem_frac <= 1.0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device.index or 0)
        total_gb = torch.cuda.get_device_properties(device).total_memory / 1024**3
        print(f"Allocator capped at {args.mem_frac:.2f} x {total_gb:.1f}GB "
              f"= {args.mem_frac * total_gb:.1f}GB (spill -> clean OOM).",
              flush=True)

    all_rows: list[dict[str, Any]] = []
    for dataset in args.datasets:
        print(f"\n========== dataset: {dataset} ==========", flush=True)
        for model in args.models:
            all_rows += profile_pair(model, dataset, args.data_root,
                                     device, args.epochs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "dataset", "num_layers", "hidden_dim", "heads",
              "edge_emb_dim", "num_bases", "status", "per_epoch_s", "peak_gb",
              "trial_est_min", "num_params"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    n_ok = sum(1 for r in all_rows if r["status"] == "ok")
    n_oom = sum(1 for r in all_rows if r["status"] == "oom")
    n_blk = sum(1 for r in all_rows if r["status"] == "blocked")
    n_err = sum(1 for r in all_rows if r["status"] == "error")
    print(f"\n=== summary: {n_ok} ok / {n_oom} oom / {n_blk} blocked / "
          f"{n_err} err -> {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
