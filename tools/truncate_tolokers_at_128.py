"""Surgically truncate the tolokers Optuna study at trial 128.

This is a second-pass repair that supersedes ``repair_tolokers_study.py``.

The Optuna ``JournalFileBackend`` stores newline-delimited JSON records.
Truncation at any line boundary leaves a valid, replayable journal --
indistinguishable from a sweep that was killed mid-flight. Optuna's resume
logic was designed for exactly that case.

Surgery
-------
1. Restore three files from their ``*_pre_cuda_storm`` backups:
     - ``optuna_runs/tolokers.log``           (binary journal)
     - ``optuna_runs/tolokers_phase_a.log``   (stdout tail)
     - ``optuna_runs/jsonl/tolokers.jsonl``   (per-trial summary rows)

2. Walk the journal NDJSON and find the byte offset at which all records
   belonging to trial numbers 0..127 have been recorded, and trial 128's
   first record has NOT. Truncate the journal there.

3. Truncate ``tolokers.jsonl`` to the first 128 rows (one row per trial).

4. Truncate ``tolokers_phase_a.log`` to remove any line that mentions
   ``trial 128`` or later. (The phase_a log line format is
   ``[tolokers] trial NNN done DDD/CCC ...``; we cut at the first such
   line whose NNN >= 128.)

After running this script, simply relaunch the sweep; Optuna will see a
study with 128 trials and resume naturally with ``trial.number=128``.

Idempotency
-----------
This script ALWAYS starts from the ``*_pre_cuda_storm`` backups, so it is
safe to run multiple times.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parents[1] / "gcn" / "optuna_runs"
JSONL_DIR = RUNS_DIR / "jsonl"

# Backups (source of truth)
BACKUP_JOURNAL = RUNS_DIR / "tolokers_pre_cuda_storm.log"
BACKUP_STDOUT  = RUNS_DIR / "tolokers_phase_a_pre_cuda_storm.log"
BACKUP_JSONL   = JSONL_DIR / "tolokers_pre_cuda_storm.jsonl"

# Live files (targets to rewrite)
LIVE_JOURNAL = RUNS_DIR / "tolokers.log"
LIVE_STDOUT  = RUNS_DIR / "tolokers_phase_a.log"
LIVE_JSONL   = JSONL_DIR / "tolokers.jsonl"

# Trial cutoff: keep 0..(CUTOFF-1), discard CUTOFF and beyond.
CUTOFF = 128


def find_journal_truncation_offset(journal_bytes: bytes, cutoff_trial: int) -> int:
    """Walk NDJSON records and return the byte offset immediately AFTER
    the last record that belongs to the first ``cutoff_trial`` trials.

    Optuna's JournalFileBackend assigns ``trial_id`` sequentially starting
    at 0 in the order CREATE_NEW_TRIAL ops are emitted. ``trial.number``
    equals the position of the trial within its study, which for a
    single-study journal equals ``trial_id``. We therefore truncate just
    before the first CREATE_NEW_TRIAL op whose 0-indexed creation order
    equals ``cutoff_trial``.

    Op codes (from optuna.storages.journal._storage):
        0 = CREATE_STUDY
        1 = DELETE_STUDY
        2 = SET_STUDY_USER_ATTR
        3 = SET_STUDY_SYSTEM_ATTR
        4 = CREATE_TRIAL
        5 = SET_TRIAL_PARAM
        6 = SET_TRIAL_STATE_VALUES
        7 = SET_TRIAL_INTERMEDIATE_VALUE
        8 = SET_TRIAL_USER_ATTR
        9 = SET_TRIAL_SYSTEM_ATTR
    """
    CREATE_TRIAL = 4
    create_count = 0
    last_good_end = 0
    offset = 0
    n = len(journal_bytes)
    while offset < n:
        nl = journal_bytes.find(b"\n", offset)
        if nl < 0:
            # Trailing partial line (shouldn't happen, but be safe).
            break
        line = journal_bytes[offset:nl]
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            raise RuntimeError(f"corrupt journal record at byte {offset}")
        op = rec.get("op_code")
        if op == CREATE_TRIAL:
            if create_count == cutoff_trial:
                # This CREATE_TRIAL is for trial #CUTOFF -> stop BEFORE it.
                return last_good_end
            create_count += 1
        last_good_end = nl + 1  # include the newline
        offset = nl + 1
    # If we never hit cutoff, the journal already has < cutoff trials.
    return last_good_end


def truncate_jsonl(path: Path, cutoff_trial: int) -> int:
    """Keep only rows whose ``trial`` (or ``trial_number``) field is < cutoff.

    Returns the count of rows kept.
    """
    kept_rows: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            raw_stripped = raw.strip()
            if not raw_stripped:
                continue
            row = json.loads(raw_stripped)
            tn = row.get("trial", row.get("trial_number"))
            if tn is None:
                # Keep header-like rows just in case.
                kept_rows.append(raw if raw.endswith("\n") else raw + "\n")
                continue
            if int(tn) < cutoff_trial:
                kept_rows.append(raw if raw.endswith("\n") else raw + "\n")
    path.write_text("".join(kept_rows), encoding="utf-8")
    return len(kept_rows)


def truncate_stdout(path: Path, cutoff_trial: int) -> int:
    """Cut the stdout log at the first '[tolokers] trial NNN ...' line
    whose NNN >= cutoff. Returns the number of lines kept.
    """
    kept: list[str] = []
    cut = False
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not cut and line.lstrip().startswith("[tolokers] trial"):
                # Format: "[tolokers] trial  NNN  done ..."
                try:
                    after_trial = line.split("trial", 1)[1].lstrip()
                    n_str = after_trial.split()[0]
                    n = int(n_str)
                    if n >= cutoff_trial:
                        cut = True
                except (IndexError, ValueError):
                    pass
            if cut:
                continue
            kept.append(line)
    path.write_text("".join(kept), encoding="utf-8")
    return len(kept)


def main() -> int:
    print(f"[truncate] cutoff = trial {CUTOFF}")
    for src, dst in [
        (BACKUP_JOURNAL, LIVE_JOURNAL),
        (BACKUP_STDOUT,  LIVE_STDOUT),
        (BACKUP_JSONL,   LIVE_JSONL),
    ]:
        if not src.exists():
            print(f"[truncate] ERROR: missing backup {src}", file=sys.stderr)
            return 1
        shutil.copyfile(src, dst)
        print(f"[truncate] restored {dst.name} from {src.name} ({dst.stat().st_size} bytes)")

    # 1. Journal
    journal_bytes = LIVE_JOURNAL.read_bytes()
    offset = find_journal_truncation_offset(journal_bytes, CUTOFF)
    LIVE_JOURNAL.write_bytes(journal_bytes[:offset])
    print(f"[truncate] journal: {len(journal_bytes)} -> {offset} bytes")

    # 2. JSONL
    kept = truncate_jsonl(LIVE_JSONL, CUTOFF)
    print(f"[truncate] jsonl: kept {kept} rows")

    # 3. Stdout
    kept_lines = truncate_stdout(LIVE_STDOUT, CUTOFF)
    print(f"[truncate] stdout: kept {kept_lines} lines")

    # 4. Smoke-test: load journal and verify trial count + best_value
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    storage = JournalStorage(JournalFileBackend(str(LIVE_JOURNAL)))
    study = optuna.load_study(study_name="tolokers", storage=storage)
    trials = study.get_trials(deepcopy=False)
    states: dict[str, int] = {}
    for t in trials:
        states[t.state.name] = states.get(t.state.name, 0) + 1
    print(f"[truncate] smoke-test: n_trials={len(trials)} states={states}")
    if len(trials) != CUTOFF:
        print(f"[truncate] WARNING: expected {CUTOFF} trials, got {len(trials)}", file=sys.stderr)
    try:
        print(f"[truncate] best_value = {study.best_value}")
        print(f"[truncate] best_params = {study.best_params}")
    except ValueError as e:
        print(f"[truncate] no completed trials yet: {e}")
    print(f"[truncate] user_attrs = {study.user_attrs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
