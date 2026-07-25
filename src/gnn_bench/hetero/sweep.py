"""Shared Phase-A / Phase-B / sweep-all drivers for the heterogeneous (HGB)
model packages (``hgcn``, ``hgat``, ``rgcn``, ``shgn``, ``han``).

These mirror the homogeneous ``gcn/*`` CLIs but optimise **validation loss**
(``best_val_loss``, *minimise*) instead of validation accuracy — matching how
the HGB models early-stop. The plateau detector uses a *relative* improvement
threshold (loss magnitudes vary widely across datasets, so an absolute epsilon
is meaningless). Phase-B re-evaluates the lowest-val-loss configs and reports
micro/macro-F1 at the best-val-loss epoch.

Each package exposes three thin CLI modules that delegate here:

    <pkg>/sweep_optuna.py -> phase_a_main(...)
    <pkg>/phase_b.py      -> phase_b_main(...)
    <pkg>/sweep_all.py    -> sweep_all_main(...)
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Callable

import numpy as np

from gnn_bench import get_spec
from gnn_bench.datasets.registry import dataset_names
from gnn_bench.tuning import (
    PlateauConfig,
    Space,
    make_storage,
    phase_b_runs,
    tune,
)

# Heterogeneous sweeps always optimise validation loss (minimise).
OBJECTIVE_KEY = "best_val_loss"
DIRECTION = "minimize"

RunOne = Callable[..., dict[str, Any]]


def _make_run_fn(run_one: RunOne, hparams_cls: Any) -> Callable[..., dict[str, Any]]:
    """Adapter: dict-hparams in (from the harness), full result dict out."""

    def _run_fn(
        dataset: str,
        split_idx: int,
        model_seed: int,
        hparams_dict: dict[str, Any],
        *,
        data_root: str,
        device: str,
    ) -> dict[str, Any]:
        hp = hparams_cls.from_dict(hparams_dict)
        return run_one(
            dataset, split_idx, model_seed, hp,
            data_root=data_root, device=device,
        )

    return _run_fn


# --------------------------------------------------------------------------- #
# Phase A — adaptive Optuna sweep (validation-loss objective)
# --------------------------------------------------------------------------- #
def phase_a_main(
    *,
    model_tag: str,
    space: Space,
    run_one: RunOne,
    hparams_cls: Any,
    argv: list[str] | None = None,
) -> int:
    """Phase-A Optuna sweep for one heterogeneous model + dataset.

    ``model_tag`` (e.g. ``"hgcn"``) only sets the default output directories.
    """
    ap = argparse.ArgumentParser(
        description=f"Phase-A Optuna sweep for {model_tag} (val-loss objective)."
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--storage-dir", default=f"{model_tag}/optuna_runs",
                    help="Per-dataset JournalStorage .log files.")
    ap.add_argument("--jsonl-dir", default=f"{model_tag}/optuna_runs/jsonl",
                    help="Per-dataset append-only JSONL trial logs.")
    ap.add_argument("--n-seeds", type=int, default=10,
                    help="Inner-loop runs per trial (median-aggregated).")
    ap.add_argument("--startup", type=int, default=50,
                    help="TPE warmup trials. initial=startup*2, cap=startup*10.")
    ap.add_argument("--patience", type=int, default=50,
                    help="Plateau patience (consecutive non-improving trials).")
    ap.add_argument("--threshold", type=float, default=0.005,
                    help="RELATIVE val-loss improvement to reset the plateau "
                         "counter (gain / (|best| + eps)).")
    ap.add_argument("--epoch-frac", type=float, default=0.5,
                    help="Phase-A epoch budget as a fraction of spec.max_epochs.")
    ap.add_argument("--sampler-seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = PlateauConfig(
        n_startup_trials=args.startup,
        patience=args.patience,
        threshold=args.threshold,
        relative=True,
    )
    summary = tune(
        args.dataset,
        space=space,
        run_fn=_make_run_fn(run_one, hparams_cls),
        storage_dir=Path(args.storage_dir),
        jsonl_dir=Path(args.jsonl_dir),
        data_root=args.data_root,
        device=args.device,
        n_seeds=args.n_seeds,
        cfg=cfg,
        sampler_seed=args.sampler_seed,
        epoch_frac=args.epoch_frac,
        objective_key=OBJECTIVE_KEY,
        direction=DIRECTION,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("best_value") is not None else 1


# --------------------------------------------------------------------------- #
# Phase B — re-evaluate lowest-val-loss configs, report micro/macro-F1
# --------------------------------------------------------------------------- #
def _load_top_k(
    study_storage: Any, study_name: str, k: int
) -> tuple[list[dict[str, Any]], bool]:
    """Return the k completed trials with the LOWEST val loss (+has_nan flag)."""
    import optuna

    study = optuna.load_study(study_name=study_name, storage=study_storage)
    completed = [
        t for t in study.get_trials(
            deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if t.value is not None
    ]
    completed.sort(key=lambda t: t.value)  # ascending = lowest val loss first
    top = [
        {"trial_number": t.number, "params": dict(t.params),
         "value": float(t.value)}
        for t in completed[:k]
    ]
    return top, bool(study.user_attrs.get("has_nan", False))


def phase_b_main(
    *,
    model_tag: str,
    run_one: RunOne,
    hparams_cls: Any,
    argv: list[str] | None = None,
) -> int:
    """Phase-B re-evaluation for one heterogeneous model + dataset.

    Selects the top-k configs by *lowest validation loss*, re-runs each at the
    full epoch budget over more seeds, and reports micro/macro-F1.
    """
    ap = argparse.ArgumentParser(
        description=f"Phase-B re-evaluation for {model_tag} (val-loss select)."
    )
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--storage-dir", default=f"{model_tag}/optuna_runs")
    ap.add_argument("--out-dir", default=f"{model_tag}/optuna_runs/phase_b")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--n-runs", type=int, default=30,
                    help="Number of (split, seed) re-evaluations per trial.")
    ap.add_argument("--force", action="store_true",
                    help="Run even if Phase-A flagged has_nan.")
    args = ap.parse_args(argv)

    spec = get_spec(args.dataset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    storage, _backend = make_storage(args.storage_dir, args.dataset)
    top, has_nan = _load_top_k(storage, args.dataset, args.top_k)

    if has_nan and not args.force:
        print(json.dumps({
            "dataset": args.dataset, "refused": True,
            "reason": "Phase-A flagged has_nan; rerun Phase-A or pass --force.",
        }, indent=2), file=sys.stderr)
        return 2
    if not top:
        print(json.dumps({"dataset": args.dataset, "refused": True,
                          "reason": "no completed trials"}, indent=2),
              file=sys.stderr)
        return 3

    runs = phase_b_runs(spec, n_runs=args.n_runs)
    per_trial_csv = out_dir / f"{args.dataset}_top{args.top_k}.csv"
    summary_csv = out_dir / "summary.csv"

    rows: list[dict[str, Any]] = []
    for rank, entry in enumerate(top, start=1):
        hp_dict = dict(entry["params"])
        hp_dict["max_epochs"] = int(spec.max_epochs)
        hp_dict["patience"] = int(spec.patience)
        hp = hparams_cls.from_dict(hp_dict)

        val_loss_vals: list[float] = []
        test_micro_vals: list[float] = []
        test_macro_vals: list[float] = []
        n_nan = 0
        for split_idx, model_seed in runs:
            res = run_one(args.dataset, split_idx, model_seed, hp,
                          data_root=args.data_root, device=args.device)
            vl = res["best_val_loss"]
            t_micro = res["test_at_best_val"]
            t_macro = res.get("test_macro", float("nan"))
            if res.get("status") == "nan" or not np.isfinite(vl):
                n_nan += 1
                continue
            val_loss_vals.append(float(vl))
            if np.isfinite(t_micro):
                test_micro_vals.append(float(t_micro))
            if np.isfinite(t_macro):
                test_macro_vals.append(float(t_macro))

        row = {
            "dataset": args.dataset,
            "rank": rank,
            "trial_number": entry["trial_number"],
            "phase_a_val_loss": entry["value"],
            "n_runs": len(val_loss_vals),
            "n_nan": n_nan,
            "val_loss_mean": float(mean(val_loss_vals)) if val_loss_vals else float("nan"),
            "val_loss_std": float(pstdev(val_loss_vals)) if len(val_loss_vals) > 1 else 0.0,
            "val_loss_median": float(median(val_loss_vals)) if val_loss_vals else float("nan"),
            "test_micro_mean": float(mean(test_micro_vals)) if test_micro_vals else float("nan"),
            "test_micro_std": float(pstdev(test_micro_vals)) if len(test_micro_vals) > 1 else 0.0,
            "test_micro_median": float(median(test_micro_vals)) if test_micro_vals else float("nan"),
            "test_macro_mean": float(mean(test_macro_vals)) if test_macro_vals else float("nan"),
            "test_macro_std": float(pstdev(test_macro_vals)) if len(test_macro_vals) > 1 else 0.0,
            **{f"hp_{k}": v for k, v in entry["params"].items()},
        }
        rows.append(row)
        print(f"[{args.dataset}] rank={rank} trial={entry['trial_number']} "
              f"val_loss={row['val_loss_mean']:.4f}±{row['val_loss_std']:.4f} "
              f"test_micro={row['test_micro_mean']:.4f}±{row['test_micro_std']:.4f} "
              f"test_macro={row['test_macro_mean']:.4f}±{row['test_macro_std']:.4f}")

    # Per-dataset CSV.
    if rows:
        with open(per_trial_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # Best config = LOWEST mean val loss. Append to the global summary.
    best_row = min(rows, key=lambda r: r["val_loss_mean"])
    write_header = not summary_csv.exists()
    with open(summary_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(best_row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(best_row)

    print(json.dumps({
        "dataset": args.dataset,
        "top_k": args.top_k,
        "n_runs_per_trial": args.n_runs,
        "best_rank": best_row["rank"],
        "best_val_loss_mean": best_row["val_loss_mean"],
        "best_test_micro_mean": best_row["test_micro_mean"],
        "best_test_macro_mean": best_row["test_macro_mean"],
        "per_trial_csv": str(per_trial_csv),
        "summary_csv": str(summary_csv),
    }, indent=2))
    return 0


# --------------------------------------------------------------------------- #
# sweep-all — sequential Phase-A driver over the HGB datasets
# --------------------------------------------------------------------------- #
def sweep_all_main(
    *,
    model_tag: str,
    sweep_module: str,
    exclude: list[str] | None = None,
    argv: list[str] | None = None,
) -> int:
    """Sequentially run Phase-A for every HGB dataset, tee-ing each subprocess.

    ``sweep_module`` is the package's Phase-A entry, e.g. ``"hgcn.sweep_optuna"``.
    ``exclude`` drops datasets from the *default* set (e.g. HAN excludes
    ``freebase``, which is CPU-only and far too slow to sweep); an explicit
    ``--datasets`` override still runs them.
    """
    exclude = exclude or []
    hgb_datasets = [d for d in dataset_names("hgb") if d not in exclude]

    ap = argparse.ArgumentParser(
        description=f"Sequential Phase-A {model_tag} sweep over HGB datasets."
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help=f"Subset of datasets to run (default: {hgb_datasets}).")
    ap.add_argument("--log-dir", default=f"{model_tag}/optuna_runs",
                    help="Where to tee per-dataset *_phase_a.log files.")
    ap.add_argument("--storage-dir", default=None,
                    help="Override JournalStorage dir (forwarded).")
    ap.add_argument("--jsonl-dir", default=None,
                    help="Override per-trial JSONL dir (forwarded).")
    args = ap.parse_args(argv)

    datasets = args.datasets if args.datasets else hgb_datasets
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    overall_start = time.time()
    print(f"=== {model_tag} sweep_all: Phase-A on {len(datasets)} datasets ===",
          flush=True)
    failures: list[tuple[str, int]] = []
    for i, ds in enumerate(datasets, 1):
        print(f"\n>>> [{i}/{len(datasets)}] {ds} >>>", flush=True)
        rc = _run_one_subprocess(
            ds, sweep_module=sweep_module, device=args.device,
            log_dir=log_dir,
            storage_dir=Path(args.storage_dir) if args.storage_dir else None,
            jsonl_dir=Path(args.jsonl_dir) if args.jsonl_dir else None,
        )
        if rc != 0:
            failures.append((ds, rc))
    total = time.time() - overall_start
    print(f"\n=== {model_tag} sweep_all: done in {total / 60:.1f} min ===",
          flush=True)
    if failures:
        print(f"=== {model_tag} sweep_all: {len(failures)} FAILURE(S): "
              f"{failures} ===", flush=True)
        return 1
    return 0


def _run_one_subprocess(
    dataset: str,
    *,
    sweep_module: str,
    device: str,
    log_dir: Path,
    storage_dir: Path | None,
    jsonl_dir: Path | None,
) -> int:
    """Subprocess-launch Phase-A for one dataset; tee output live + to log."""
    log_path = log_dir / f"{dataset}_phase_a.log"
    cmd = [
        sys.executable, "-u", "-m", sweep_module,
        "--dataset", dataset, "--device", device,
    ]
    if storage_dir is not None:
        cmd += ["--storage-dir", str(storage_dir)]
    if jsonl_dir is not None:
        cmd += ["--jsonl-dir", str(jsonl_dir)]
    t0 = time.time()
    print(f"=== {dataset}  (log: {log_path}) ===", flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"\n=== START {time.strftime('%Y-%m-%d %H:%M:%S')} "
                f"cmd={' '.join(cmd)} ===\n")
        f.flush()
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                sys.stdout.write(line); sys.stdout.flush()
                f.write(line); f.flush()
        finally:
            rc = proc.wait()
            f.write(f"=== END rc={rc} "
                    f"elapsed={(time.time() - t0) / 60:.1f}min ===\n")
            f.flush()
    dt = time.time() - t0
    tag = "OK" if rc == 0 else f"FAIL(rc={rc})"
    print(f"=== {dataset} {tag} in {dt / 60:.1f} min ===", flush=True)
    return rc
