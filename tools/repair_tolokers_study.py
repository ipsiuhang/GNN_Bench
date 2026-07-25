"""One-off repair for the tolokers Optuna study after a sticky-CUDA storm.

Background
----------
The original 500-trial sweep on `tolokers` ran to cap. At trial 128 a
`cudaErrorUnknown` was raised inside the trial body; once CUDA's context is
poisoned, every subsequent `.cuda()` call in the same Python process raises
the same error. Optuna's `except Exception` handler marked trials 128..end
as `FAIL` and the loop kept going until cap=500 was exhausted (395 FAILs).

`best_value=0.8233` was found before trial 128 and is intact in COMPLETE
observations. Plateau was at 5/50 when failures started, so TPE was still
actively searching -- there is real upside to resuming.

Why this script
---------------
Optuna 4.8 `JournalStorage` is append-only: no `delete_trial` API, no
journal opcode for trial deletion. Direct in-place surgery is infeasible.

Instead we copy the non-FAIL trials into a fresh journal:

  - source:  tolokers_pre_cuda_storm.log   (backup of the corrupted study)
  - target:  tolokers.log                   (rebuilt -- 0 FAILs)

The rebuilt study contains exactly the COMPLETE + PRUNED trials, in their
original order. `phase_a_done`, `patience_counter`, `n_collisions` user
attributes are copied over. The resume short-circuit in tune.py looks at
`phase_a_done`; we deliberately do NOT copy that key, so resume proceeds
normally.

After running this script, simply re-launch:

    python -m gcn.sweep_optuna --dataset tolokers --device cuda

The resume logic will see `n_done` ~= 87 (completed) + (real prunes) and
TPE will pick up from where it left off.
"""
from __future__ import annotations

import sys
from pathlib import Path

import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import FrozenTrial, TrialState

RUNS_DIR = Path(__file__).resolve().parents[1] / "gcn" / "optuna_runs"
SOURCE_NAME = "tolokers_pre_cuda_storm.log"
TARGET_NAME = "tolokers.log"
STUDY_NAME = "tolokers"

# user_attrs we explicitly do NOT copy onto the rebuilt study, because they
# would re-trigger the resume short-circuit.
DROP_STUDY_ATTRS = {"phase_a_done"}


def _open_storage(path: Path) -> JournalStorage:
    backend = JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path)))
    return JournalStorage(backend)


def _clone_trial(t: FrozenTrial) -> FrozenTrial:
    """Return a FrozenTrial suitable for `study.add_trial`.

    `trial_id` is omitted -- it's a private storage-internal ID and the
    target storage will assign a fresh one when the trial is added.
    """
    return FrozenTrial(
        number=t.number,  # ignored by add_trial but retained for clarity
        state=t.state,
        value=t.value,
        datetime_start=t.datetime_start,
        datetime_complete=t.datetime_complete,
        params=dict(t.params),
        distributions=dict(t.distributions),
        user_attrs=dict(t.user_attrs),
        system_attrs=dict(t.system_attrs),
        intermediate_values=dict(t.intermediate_values),
        trial_id=-1,
    )


def main() -> int:
    source = RUNS_DIR / SOURCE_NAME
    target = RUNS_DIR / TARGET_NAME

    if not source.exists():
        print(f"ERROR: source backup not found: {source}", file=sys.stderr)
        return 1

    # Safety: refuse to clobber an existing target larger than source/4 unless
    # the caller has clearly already moved the corrupted file aside.
    if target.exists():
        if target.stat().st_size > source.stat().st_size // 4:
            print(
                f"ERROR: target {target} already exists and is not a stub. "
                f"Remove it (or move it aside) before running this script.",
                file=sys.stderr,
            )
            return 1
        target.unlink()

    # Open source READ-ONLY by convention (Optuna doesn't enforce, but we
    # only call read methods on it).
    print(f"[repair] opening source: {source}")
    src_storage = _open_storage(source)
    src_study = optuna.load_study(study_name=STUDY_NAME, storage=src_storage)

    all_trials = src_study.get_trials(deepcopy=False)
    by_state: dict[TrialState, int] = {}
    for t in all_trials:
        by_state[t.state] = by_state.get(t.state, 0) + 1
    print(f"[repair] source state breakdown: "
          f"{ {s.name: n for s, n in by_state.items()} }")
    print(f"[repair] source best_value: {src_study.best_value}")
    print(f"[repair] source best_params: {src_study.best_params}")

    # Filter: keep COMPLETE + PRUNED. Drop FAIL + RUNNING + WAITING.
    keep = [t for t in all_trials if t.state in (TrialState.COMPLETE, TrialState.PRUNED)]
    drop = [t for t in all_trials if t not in keep]
    print(f"[repair] keeping {len(keep)} non-FAIL trials, dropping {len(drop)}")

    # Sort by original number so TPE's observation order is preserved.
    keep.sort(key=lambda t: t.number)

    # Build the target study.
    print(f"[repair] creating target: {target}")
    tgt_storage = _open_storage(target)
    tgt_study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=tgt_storage,
        direction=src_study.direction.name.lower(),  # "maximize" / "minimize"
        load_if_exists=False,
    )

    # Copy study-level user attrs, minus the ones that would short-circuit
    # resume (`phase_a_done`).
    for k, v in src_study.user_attrs.items():
        if k in DROP_STUDY_ATTRS:
            print(f"[repair] dropping study attr: {k}={v!r}")
            continue
        tgt_study.set_user_attr(k, v)

    # Add trials one by one.
    n_copied = 0
    for t in keep:
        tgt_study.add_trial(_clone_trial(t))
        n_copied += 1
    print(f"[repair] copied {n_copied} trials into target study")

    # Verify.
    tgt_trials = tgt_study.get_trials(deepcopy=False)
    tgt_state = {s.name: 0 for s in TrialState}
    for t in tgt_trials:
        tgt_state[t.state.name] += 1
    print(f"[repair] target state breakdown: "
          f"{ {k: v for k, v in tgt_state.items() if v} }")
    print(f"[repair] target best_value: {tgt_study.best_value}")
    print(f"[repair] target best_params: {tgt_study.best_params}")
    print(f"[repair] target user_attrs: {dict(tgt_study.user_attrs)}")

    if tgt_study.best_value != src_study.best_value:
        print(
            f"WARNING: best_value mismatch! src={src_study.best_value} "
            f"tgt={tgt_study.best_value}",
            file=sys.stderr,
        )
        return 2

    print(f"[repair] DONE. Re-launch with: "
          f"python -m gcn.sweep_optuna --dataset tolokers --device cuda")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
