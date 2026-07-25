"""Shared Phase-A / Phase-B / sweep-all drivers for homogeneous models
(``gcn``, ``gat``, ``sage``).

Mirrors the API shape of ``gnn_bench.hetero.sweep`` but keeps the
homogeneous protocol:

  * Phase-A objective: ``best_val_metric`` (direction from ``DatasetSpec``)
  * Plateau: absolute threshold (default 0.0005), not relative
  * Phase-B: rank by metric direction; CSV columns ``val_mean`` / ``test_mean``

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
from typing import Any, Callable, Sequence

import numpy as np

from gnn_bench import get_spec
from gnn_bench.tuning import (
    PlateauConfig,
    Space,
    make_storage,
    phase_b_runs,
    tune,
)

# Homogeneous Phase-A optimises the primary validation metric.
OBJECTIVE_KEY = "best_val_metric"

# Explicit production sweep list (not auto-built from the registry).
# Order: Planetoid → Amazon → Coauthor → WebKB → Actor →
# Platonov-filtered → Heterophilous. Must stay stable for resume / logs.
# When adding a homogeneous DatasetSpec, also append here if it should be
# part of sweep_all.
HOMO_DATASETS: tuple[str, ...] = (
    "cora", "citeseer", "pubmed",
    "computers", "photo",
    "cs", "physics",
    "texas", "wisconsin", "cornell",
    "actor",
    "chameleon_filtered", "squirrel_filtered",
    "roman_empire", "amazon_ratings", "questions",
    "minesweeper", "tolokers",
)

RunOne = Callable[..., dict[str, Any]]


def homo_dataset_names() -> list[str]:
    """Return the canonical 18 homogeneous dataset names in sweep order."""
    return list(HOMO_DATASETS)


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
# Phase A — adaptive Optuna sweep (validation-metric objective)
# --------------------------------------------------------------------------- #
def phase_a_main(
    *,
    model_tag: str,
    space: Space,
    run_one: RunOne,
    hparams_cls: Any,
    argv: list[str] | None = None,
) -> int:
    """Phase-A Optuna sweep for one homogeneous model + dataset.

    ``model_tag`` (e.g. ``"gcn"``) only sets the default output directories.
    """
    ap = argparse.ArgumentParser(
        description=f"Phase-A Optuna sweep for {model_tag}."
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
    ap.add_argument("--threshold", type=float, default=0.0005,
                    help="Absolute improvement to reset plateau counter.")
    ap.add_argument("--epoch-frac", type=float, default=0.5,
                    help="Phase-A epoch budget as a fraction of spec.max_epochs.")
    ap.add_argument("--sampler-seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = PlateauConfig(
        n_startup_trials=args.startup,
        patience=args.patience,
        threshold=args.threshold,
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
        # direction defaults to spec.score_direction inside tune()
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("best_value") is not None else 1


# --------------------------------------------------------------------------- #
# Phase B — re-evaluate top metric configs
# --------------------------------------------------------------------------- #
def _load_top_k(
    study_storage: Any, study_name: str, k: int, direction: str
) -> tuple[list[dict[str, Any]], bool]:
    """Return the top-k completed trials sorted by study direction (+has_nan)."""
    import optuna

    study = optuna.load_study(study_name=study_name, storage=study_storage)
    completed = [
        t for t in study.get_trials(
            deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if t.value is not None
    ]
    completed.sort(
        key=lambda t: t.value, reverse=(direction == "maximize")
    )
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
    """Phase-B re-evaluation for one homogeneous model + dataset."""
    ap = argparse.ArgumentParser(
        description=f"Phase-B re-evaluation for {model_tag}."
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
    try:
        top, has_nan = _load_top_k(
            storage, args.dataset, args.top_k, spec.score_direction
        )
    except KeyError:
        # Empty / missing JournalStorage study (no Phase-A run yet).
        print(json.dumps({
            "dataset": args.dataset, "refused": True,
            "reason": "no study / no completed trials",
        }, indent=2), file=sys.stderr)
        return 3

    if has_nan and not args.force:
        print(json.dumps({
            "dataset": args.dataset,
            "refused": True,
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

        val_vals: list[float] = []
        test_vals: list[float] = []
        n_nan = 0
        for split_idx, model_seed in runs:
            res = run_one(args.dataset, split_idx, model_seed, hp,
                          data_root=args.data_root, device=args.device)
            v = res["best_val_metric"]
            t_ = res["test_at_best_val"]
            if res["status"] == "nan" or not np.isfinite(v):
                n_nan += 1
                continue
            val_vals.append(float(v))
            if np.isfinite(t_):
                test_vals.append(float(t_))

        row = {
            "dataset": args.dataset,
            "rank": rank,
            "trial_number": entry["trial_number"],
            "phase_a_value": entry["value"],
            "n_runs": len(val_vals),
            "n_nan": n_nan,
            "val_mean": float(mean(val_vals)) if val_vals else float("nan"),
            "val_std": float(pstdev(val_vals)) if len(val_vals) > 1 else 0.0,
            "val_median": float(median(val_vals)) if val_vals else float("nan"),
            "test_mean": float(mean(test_vals)) if test_vals else float("nan"),
            "test_std": float(pstdev(test_vals)) if len(test_vals) > 1 else 0.0,
            "test_median": float(median(test_vals)) if test_vals else float("nan"),
            **{f"hp_{k}": v for k, v in entry["params"].items()},
        }
        rows.append(row)
        print(f"[{args.dataset}] rank={rank} trial={entry['trial_number']} "
              f"val={row['val_mean']:.4f}±{row['val_std']:.4f} "
              f"test={row['test_mean']:.4f}±{row['test_std']:.4f}")

    if rows:
        with open(per_trial_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    best_row = max(rows, key=lambda r: r["val_mean"]) if spec.score_direction == "maximize" \
        else min(rows, key=lambda r: r["val_mean"])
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
        "best_val_mean": best_row["val_mean"],
        "best_test_mean": best_row["test_mean"],
        "per_trial_csv": str(per_trial_csv),
        "summary_csv": str(summary_csv),
    }, indent=2))
    return 0


# --------------------------------------------------------------------------- #
# sweep-all — sequential Phase-A over homogeneous datasets
# --------------------------------------------------------------------------- #
def sweep_all_main(
    *,
    model_tag: str,
    sweep_module: str,
    datasets: Sequence[str] | None = None,
    argv: list[str] | None = None,
) -> int:
    """Sequentially run Phase-A for every homogeneous dataset, tee-ing output.

    ``sweep_module`` is the package's Phase-A entry, e.g. ``"gcn.sweep_optuna"``.
    """
    default_datasets = list(datasets) if datasets is not None else homo_dataset_names()

    ap = argparse.ArgumentParser(
        description=f"Sequential Phase-A {model_tag} sweep over all datasets."
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-dir", default=f"{model_tag}/optuna_runs",
                    help="Where to tee per-dataset *_phase_a.log files.")
    ap.add_argument("--storage-dir", default=None,
                    help="Override JournalStorage dir (forwarded to sweep_optuna).")
    ap.add_argument("--jsonl-dir", default=None,
                    help="Override per-trial JSONL dir (forwarded to sweep_optuna).")
    args = ap.parse_args(argv)

    log_dir = Path(args.log_dir)
    storage_dir = Path(args.storage_dir) if args.storage_dir else None
    jsonl_dir = Path(args.jsonl_dir) if args.jsonl_dir else None

    overall_start = time.time()
    # Banner includes model_tag so multi-model logs are unambiguous
    # (implementation lives in gnn_bench.homo.sweep.sweep_all_main).
    print(
        f"=== {model_tag} sweep_all (homo): Phase-A on "
        f"{len(default_datasets)} datasets ===",
        flush=True,
    )
    print(
        f"    log_dir={log_dir}  storage_dir={storage_dir}  jsonl_dir={jsonl_dir}",
        flush=True,
    )
    failures: list[tuple[str, int]] = []
    for i, ds in enumerate(default_datasets, 1):
        print(f"\n>>> [{i}/{len(default_datasets)}] {ds} >>>", flush=True)
        rc = _run_one_subprocess(
            ds, sweep_module=sweep_module, device=args.device,
            log_dir=log_dir, storage_dir=storage_dir, jsonl_dir=jsonl_dir,
        )
        if rc != 0:
            failures.append((ds, rc))
    total = time.time() - overall_start
    print(
        f"\n=== {model_tag} sweep_all (homo): done in {total / 60:.1f} min ===",
        flush=True,
    )
    if failures:
        print(
            f"=== {model_tag} sweep_all (homo): {len(failures)} FAILURE(S): "
            f"{failures} ===",
            flush=True,
        )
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
    log_dir.mkdir(parents=True, exist_ok=True)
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
                sys.stdout.write(line)
                sys.stdout.flush()
                f.write(line)
                f.flush()
        finally:
            rc = proc.wait()
            f.write(f"=== END rc={rc} "
                    f"elapsed={(time.time() - t0) / 60:.1f}min ===\n")
            f.flush()
    dt = time.time() - t0
    tag = "OK" if rc == 0 else f"FAIL(rc={rc})"
    print(f"=== {dataset} {tag} in {dt / 60:.1f} min ===", flush=True)
    return rc
