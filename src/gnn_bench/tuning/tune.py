"""Adaptive ask/tell loop with rolling per-trial plateau stopping.

This is the entry point invoked by CLI scripts. Generic over `run_fn` —
callers must inject a model-specific trainer (e.g. ``gcn.train.run_one``).
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Callable

import optuna
from optuna.samplers import TPESampler
from optuna.study import StudyDirection
from optuna.trial import TrialState

from optuna.pruners import MedianPruner  # re-exported for tests that patch it

from .pruners import TwoLevelPruner

from .objective import RunFn, build_objective, phase_a_runs
from .plateau import PlateauConfig
from .space import Space
from .storage import make_storage


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def _is_oom_error(exc: BaseException) -> bool:
    """True for a CUDA out-of-memory condition (and only that).

    Matches ``torch.cuda.OutOfMemoryError`` (by class name, to avoid importing
    torch here) and the generic CUDA OOM ``RuntimeError`` message. Deliberately
    NARROW: cuBLAS / cuDNN / other CUDA errors stay FAIL, because those can be
    config or transient faults rather than a true capacity limit -- we must not
    silently skip a cell that would actually run.
    """
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return "out of memory" in str(exc).lower()


def _log_progress(
    *,
    dataset: str,
    trial_number: int,
    n_done: int,
    cap: int,
    state: str,
    value: float | None,
    best_so_far: float,
    patience_counter: int,
    patience_cap: int,
    n_collisions: int,
    n_oom: int = 0,
) -> None:
    """Single-line progress message printed to stdout (flushed)."""
    if value is None:
        val_str = "     -"
    else:
        val_str = f"{value:>6.4f}"
    if math.isinf(best_so_far):
        best_str = "     -"
    else:
        best_str = f"{best_so_far:>6.4f}"
    # Pruned trials never produce a final median; the displayed value is
    # the best running-median reached before the pruner fired. Label it
    # explicitly so the reader doesn't mistake it for a final score.
    # ``state`` may be ``pruned`` or ``pruned@<k>`` (step at which pruned).
    value_label = "best_int" if state.startswith("pruned") else "val     "
    msg = (
        f"[{dataset}] trial {trial_number:>4d}  done {n_done:>3d}/{cap}  "
        f"state={state:<9s}  {value_label}={val_str}  best={best_str}  "
        f"plateau={patience_counter:>3d}/{patience_cap}  collisions={n_collisions}"
        f"  oom={n_oom}"
    )
    print(msg, flush=True)
    sys.stdout.flush()


def run_adaptive_study(
    *,
    dataset: str,
    spec: Any,
    space: Space,
    run_fn: RunFn,
    storage_dir: Path | str,
    jsonl_dir: Path | str,
    data_root: str,
    device: str,
    n_seeds: int = 10,
    cfg: PlateauConfig | None = None,
    sampler_seed: int = 0,
    epoch_frac: float = 0.5,
    objective_key: str = "best_val_metric",
    direction: str | None = None,
) -> dict[str, Any]:
    """Run an adaptive Phase-A study for one dataset.

    Returns a summary dict with:
        dataset, n_trials, n_completed, n_pruned, n_failed, n_collisions,
        stopped_by ('plateau' | 'cap' | 'budget'), best_value, best_params,
        has_nan, direction.

    Args:
        objective_key: result-dict key optimised by the study. Defaults to
            ``"best_val_metric"``; hetero sweeps pass ``"best_val_loss"``.
        direction: study direction override (``"maximize"`` / ``"minimize"``).
            Defaults to ``spec.score_direction``. Must be paired with
            ``objective_key`` (e.g. loss -> ``"minimize"``).
    """
    cfg = cfg or PlateauConfig()
    storage_dir = Path(storage_dir)
    jsonl_dir = Path(jsonl_dir)
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = jsonl_dir / f"{dataset}.jsonl"

    direction = direction if direction is not None else spec.score_direction

    sampler = TPESampler(
        seed=sampler_seed,
        multivariate=True,
        n_startup_trials=cfg.n_startup_trials,
        n_ei_candidates=100,
    )
    # TwoLevelPruner = PercentilePruner(75) at steps 3-4 (gentle bottom-quartile
    # cut) then MedianPruner at step >= 5 (standard 50% cut). The two-level
    # schedule avoids the over-pruning failure mode seen on heterophilic
    # datasets (questions, minesweeper, tolokers) where a single MedianPruner
    # with a low warmup killed almost every post-startup trial. Pruned trials
    # remain visible to TPE's KDE (in the above/g(x) bucket), so PRUNED
    # feedback still informs the sampler. See repo memory
    # optuna-tpe-pruner-interaction.md for the collision branch (orthogonal).
    pruner = TwoLevelPruner(
        n_startup_trials=cfg.n_startup_trials,
    )

    storage, _backend = make_storage(storage_dir, dataset)
    study = optuna.create_study(
        study_name=dataset,
        storage=storage,
        sampler=sampler,
        pruner=pruner,
        direction=direction,
        load_if_exists=True,
    )

    # Resume short-circuit: if this study previously reached a terminal
    # stop (plateau / cap / budget), don't run any more trials.
    prior_stop = study.user_attrs.get("phase_a_done")
    if prior_stop:
        print(f"[{dataset}] already completed (stopped_by={prior_stop}); "
              f"skipping.", flush=True)
        return _summarise(
            dataset=dataset, study=study, n_done_this_run=0,
            n_collisions_this_run=0, stopped_by=str(prior_stop),
            direction=direction,
        )

    # Phase-A budget
    max_epochs_a = math.ceil(spec.max_epochs * epoch_frac)
    patience_a = spec.patience  # NOT halved

    runs = phase_a_runs(spec, n_runs=n_seeds)
    objective = build_objective(
        dataset=dataset, spec=spec, space=space, runs=runs,
        max_epochs=max_epochs_a, patience=patience_a,
        data_root=data_root, device=device, study=study, run_fn=run_fn,
        objective_key=objective_key,
    )

    # Recover state on resume.
    # `seen` = cells with a *finished* outcome (COMPLETE/PRUNED/FAIL). Used
    # for the collision check and to exclude from new enqueues.
    # `already_enqueued` = cells with WAITING/RUNNING trials from a prior
    # interrupted run. Used ONLY to skip duplicate enqueues; NOT in `seen`
    # because the trials haven't completed yet -- if put in `seen`, the
    # collision check would fire when ask() pops the WAITING trial.
    seen: set[tuple] = set()
    for t in study.get_trials(
        deepcopy=False,
        states=(TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL),
    ):
        if t.params:
            try:
                seen.add(space.cell_key(t.params))
            except KeyError:
                pass  # incomplete params from interrupted ask
    already_enqueued: set[tuple] = set()
    for t in study.get_trials(
        deepcopy=False,
        states=(TrialState.WAITING, TrialState.RUNNING),
    ):
        # Pre-enqueued trials (via study.enqueue_trial) store their params
        # under system_attrs["fixed_params"], NOT t.params (which stays
        # empty {} until ask() pops them). Without this fallback,
        # already_enqueued is empty on resume and the harness re-rolls
        # cells already pending in WAITING -> duplicate enqueues ->
        # collision spikes when the queue is later popped.
        eff_params = t.params or (t.system_attrs or {}).get("fixed_params", {})
        if eff_params:
            try:
                already_enqueued.add(space.cell_key(eff_params))
            except KeyError:
                pass

    completed = [
        t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if t.value is not None
    ]
    if completed:
        if direction == "maximize":
            best_so_far = max(t.value for t in completed)
        else:
            best_so_far = min(t.value for t in completed)
    else:
        best_so_far = -math.inf if direction == "maximize" else math.inf

    n_done = len(study.get_trials(
        deepcopy=False,
        states=(TrialState.COMPLETE, TrialState.PRUNED, TrialState.FAIL),
    ))
    # Subtract collision-tagged trials so they don't eat the cap on resume.
    # Collisions are stored as PRUNED with user_attr["collision"]=True (so TPE
    # gets bad-cell feedback). Older logs may have them as FAIL — check both.
    n_collision_tagged = sum(
        1 for t in study.get_trials(
            deepcopy=False, states=(TrialState.PRUNED, TrialState.FAIL)
        )
        if t.user_attrs.get("collision")
    )
    n_done -= n_collision_tagged
    # OOM-skipped trials are stored as PRUNED with user_attr["oom"]=True (so TPE
    # gets bad-cell feedback and steers away). Like collisions, they are
    # infeasible non-observations and must NOT consume the Phase-A cap.
    n_oom_tagged = sum(
        1 for t in study.get_trials(deepcopy=False, states=(TrialState.PRUNED,))
        if t.user_attrs.get("oom")
    )
    n_done -= n_oom_tagged
    # Resume-persistent counters (stored in study.user_attrs).
    patience_counter = int(study.user_attrs.get("patience_counter", 0))
    n_collisions = int(study.user_attrs.get("n_collisions", 0))
    n_oom = int(study.user_attrs.get("n_oom", 0))
    stopped_by = "cap"

    # Startup sampling-without-replacement. TPE's random startup phase
    # samples each categorical dim independently, so on small grids
    # (e.g. 960 cells with n_startup=50) ~1.3 collisions are expected
    # during startup, wasting budget that would otherwise be informative
    # observations. Pre-enqueue (n_startup_trials - n_done) random-unseen
    # cells so ask() pops them before TPE's internal random sampler runs.
    # Enqueued trials become normal COMPLETE observations that feed TPE's
    # KDE -- identical effect to TPE's own startup, just guaranteed unique.
    # On resume, only enqueue what's still missing.
    n_startup_remaining = max(0, cfg.n_startup_trials - n_done)
    if n_startup_remaining > 0:
        enqueue_rng = random.Random(sampler_seed)
        new_enqueued: set[tuple] = set()
        for _ in range(n_startup_remaining):
            exclude = seen | already_enqueued | new_enqueued
            cell = space.random_unseen(exclude, enqueue_rng)
            if cell is None:
                break  # grid exhausted during startup (only on tiny grids)
            study.enqueue_trial(cell)
            new_enqueued.add(space.cell_key(cell))

    while n_done < cfg.cap:
        trial = study.ask()
        params = space.suggest(trial)
        key = space.cell_key(params)
        if key in seen:
            # Collision: TPE re-proposed an already-evaluated cell. Mark the
            # trial as PRUNED (NOT FAIL) and tag it with collision=True.
            #
            # Why PRUNED, not FAIL: Optuna 4.8 TPESampler samples from states
            # (COMPLETE, PRUNED) only — FAIL trials are invisible to the KDE.
            # A PRUNED trial with no intermediate_values gets a constant bad
            # sort score in _get_pruned_trial_score, so it lands in the
            # `above_trials` bucket (g(x)) and tells TPE "this cell is bad".
            # On the next ask(), TPE moves elsewhere — the loop self-corrects.
            # Telling FAIL gives TPE zero feedback → it re-proposes the same
            # cell → collision death spiral (101 collisions vs baseline's ~36).
            #
            # Why no enqueue_trial(fresh) random fallback: enqueued trials
            # complete as normal COMPLETE observations that DO feed TPE's KDE.
            # Injecting one uniformly-random cell per collision corrupts the
            # posterior with trash samples. With PRUNED feedback, TPE moves on
            # its own and no random fill is needed.
            trial.set_user_attr("collision", True)
            study.tell(trial, state=TrialState.PRUNED)
            n_collisions += 1
            study.set_user_attr("n_collisions", n_collisions)
            if len(seen) >= space.grid_size:
                stopped_by = "budget"  # full grid exhausted
                break
            continue
        seen.add(key)

        trial_value: float | None = None
        trial_state = "completed"
        try:
            value = objective(trial)
            study.tell(trial, value)
            n_done += 1
            trial_value = float(value)
            _append_jsonl(jsonl_path, {
                "trial_number": trial.number,
                "params": params,
                "value": float(value),
                "n_nan_seeds": trial.user_attrs.get("n_nan_seeds", 0),
            })
        except optuna.TrialPruned:
            study.tell(trial, state=TrialState.PRUNED)
            n_done += 1
            # Extract best running-median reached before prune so the
            # log line is informative (val column shows where it stalled).
            # `Trial` does not expose intermediate_values in this Optuna
            # version; fetch the FrozenTrial post-tell instead.
            frozen = study._storage.get_trial(trial._trial_id)
            inter = dict(frozen.intermediate_values)
            if inter:
                if study.direction == StudyDirection.MAXIMIZE:
                    best_intermediate = max(inter.values())
                else:
                    best_intermediate = min(inter.values())
                pruned_at_step = max(inter.keys())
                trial_state = f"pruned@{pruned_at_step}"
            else:
                best_intermediate = None
                pruned_at_step = None
                trial_state = "pruned"
            trial_value = best_intermediate
            _append_jsonl(jsonl_path, {
                "trial_number": trial.number, "params": params,
                "value": None, "pruned": True,
                "best_intermediate": best_intermediate,
                "pruned_at_step": pruned_at_step,
                "n_nan_seeds": trial.user_attrs.get("n_nan_seeds", 0),
            })
            _log_progress(
                dataset=dataset, trial_number=trial.number,
                n_done=n_done, cap=cfg.cap, state=trial_state,
                value=best_intermediate, best_so_far=best_so_far,
                patience_counter=patience_counter, patience_cap=cfg.patience,
                n_collisions=n_collisions, n_oom=n_oom,
            )
            # Pruned trials cannot improve best; if past warmup, advance the
            # plateau counter. Otherwise heavy-prune regimes silently disable
            # early-stop (counter stuck at 0) and the sweep runs to cap.
            if n_done > cfg.initial:
                patience_counter += 1
                study.set_user_attr("patience_counter", patience_counter)
                if patience_counter >= cfg.patience:
                    stopped_by = "plateau"
                    break
            continue
        except Exception as e:
            if _is_oom_error(e):
                # The model+data don't fit on this GPU. Treat exactly like a
                # collision: tell PRUNED so TPE's KDE sees a "bad" cell and
                # steers AWAY (FAIL would be invisible to the sampler -> it
                # would keep re-proposing the same OOM corner), tag oom=True,
                # and do NOT consume the cap or plateau patience -- an
                # infeasible cell is not an informative observation. The cell
                # is already in `seen`, so it is never re-proposed; the PRUNED
                # state keeps it excluded on resume. The OOM journal line is
                # also the authoritative "not attempted (infeasible)" record.
                #
                # NOTE: on Windows the CUDA allocator may back an over-budget
                # allocation with system RAM (silent spill) instead of raising
                # -- in that regime this branch never fires and the trial runs
                # ~10-25x slower. Production sweeps should cap the allocator
                # (torch.cuda.set_per_process_memory_fraction) to force a clean
                # OutOfMemoryError here.
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                trial.set_user_attr("oom", True)
                trial.set_user_attr("error_type", type(e).__name__)
                trial.set_user_attr("error_msg", str(e)[:500])
                study.tell(trial, state=TrialState.PRUNED)
                n_oom += 1
                study.set_user_attr("n_oom", n_oom)
                _append_jsonl(jsonl_path, {
                    "trial_number": trial.number, "params": params,
                    "value": None, "oom": True,
                    "error_type": type(e).__name__,
                })
                _log_progress(
                    dataset=dataset, trial_number=trial.number,
                    n_done=n_done, cap=cfg.cap, state="oom",
                    value=None, best_so_far=best_so_far,
                    patience_counter=patience_counter, patience_cap=cfg.patience,
                    n_collisions=n_collisions, n_oom=n_oom,
                )
                if len(seen) >= space.grid_size:
                    stopped_by = "budget"  # full grid exhausted (all infeasible)
                    break
                continue
            # Persist failure fingerprint as user_attrs BEFORE tell()
            # (Optuna rejects writes on finished trials). This makes a CUDA
            # storm diagnosable from the journal alone -- no JSONL grep
            # needed -- and lets downstream tooling distinguish e.g.
            # cudaErrorUnknown from torch.cuda.OutOfMemoryError or a
            # plain ValueError.
            error_type = type(e).__name__
            error_msg = str(e)[:500]
            trial.set_user_attr("error_type", error_type)
            trial.set_user_attr("error_msg", error_msg)
            study.tell(trial, state=TrialState.FAIL)
            n_done += 1
            trial_state = "failed"
            _append_jsonl(jsonl_path, {
                "trial_number": trial.number, "params": params,
                "value": None, "failed": True,
                "error_type": error_type, "error": error_msg,
            })
            _log_progress(
                dataset=dataset, trial_number=trial.number,
                n_done=n_done, cap=cfg.cap, state=trial_state,
                value=None, best_so_far=best_so_far,
                patience_counter=patience_counter, patience_cap=cfg.patience,
                n_collisions=n_collisions, n_oom=n_oom,
            )
            continue

        # Rolling per-trial plateau check (only after initial trials).
        if n_done <= cfg.initial:
            if direction == "maximize" and value > best_so_far:
                best_so_far = value
            elif direction == "minimize" and value < best_so_far:
                best_so_far = value
            _log_progress(
                dataset=dataset, trial_number=trial.number,
                n_done=n_done, cap=cfg.cap, state=trial_state,
                value=trial_value, best_so_far=best_so_far,
                patience_counter=patience_counter, patience_cap=cfg.patience,
                n_collisions=n_collisions, n_oom=n_oom,
            )
            continue

        improved = cfg.is_improvement(best_so_far, value, direction)
        if improved:
            best_so_far = value
            patience_counter = 0
        else:
            patience_counter += 1
        study.set_user_attr("patience_counter", patience_counter)
        _log_progress(
            dataset=dataset, trial_number=trial.number,
            n_done=n_done, cap=cfg.cap, state=trial_state,
            value=trial_value, best_so_far=best_so_far,
            patience_counter=patience_counter, patience_cap=cfg.patience,
            n_collisions=n_collisions, n_oom=n_oom,
        )
        if patience_counter >= cfg.patience:
            stopped_by = "plateau"
            break

    # Persist terminal stop reason so resume can short-circuit.
    study.set_user_attr("phase_a_done", stopped_by)

    return _summarise(
        dataset=dataset, study=study, n_done_this_run=n_done,
        n_collisions_this_run=n_collisions, stopped_by=stopped_by,
        direction=direction,
    )


def _summarise(
    *,
    dataset: str,
    study: optuna.Study,
    n_done_this_run: int,
    n_collisions_this_run: int,
    stopped_by: str,
    direction: str,
) -> dict[str, Any]:
    """Build the summary dict from the current study state."""
    completed_final = [
        t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if t.value is not None
    ]
    pruned_count = len(study.get_trials(
        deepcopy=False, states=(TrialState.PRUNED,)))
    failed_count = len(study.get_trials(
        deepcopy=False, states=(TrialState.FAIL,)))
    oom_count = sum(
        1 for t in study.get_trials(deepcopy=False, states=(TrialState.PRUNED,))
        if t.user_attrs.get("oom"))
    try:
        best_trial = study.best_trial if completed_final else None
    except ValueError:
        best_trial = None

    return {
        "dataset": dataset,
        "n_trials": n_done_this_run,
        "n_completed": len(completed_final),
        "n_pruned": pruned_count,
        "n_failed": failed_count,
        "n_collisions": n_collisions_this_run,
        "n_oom": oom_count,
        "stopped_by": stopped_by,
        "best_value": float(best_trial.value) if best_trial else None,
        "best_params": dict(best_trial.params) if best_trial else None,
        "has_nan": bool(study.user_attrs.get("has_nan", False)),
        "direction": direction,
    }


def tune(
    dataset: str,
    *,
    space: Space,
    run_fn: RunFn,
    storage_dir: Path | str,
    jsonl_dir: Path | str,
    data_root: str,
    device: str,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper: look up spec by dataset name, then dispatch."""
    from gnn_bench import get_spec
    spec = get_spec(dataset)
    return run_adaptive_study(
        dataset=dataset, spec=spec, space=space, run_fn=run_fn,
        storage_dir=storage_dir, jsonl_dir=jsonl_dir,
        data_root=data_root, device=device, **kwargs,
    )
