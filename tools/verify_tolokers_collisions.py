"""Read-only verification that every PRUNED trial in tolokers study collides
with an earlier-evaluated trial of identical params. Does NOT modify the journal."""
from __future__ import annotations

import sys
from pathlib import Path

import optuna
from optuna.storages.journal import JournalFileBackend
from optuna.storages import JournalStorage
from optuna.trial import TrialState

LOG = Path(__file__).resolve().parent.parent / "gat" / "optuna_runs" / "tolokers.log"

# Open read-only; JournalFileBackend defaults to read+append but we won't write.
storage = JournalStorage(JournalFileBackend(str(LOG)))
studies = optuna.get_all_study_summaries(storage=storage)
assert len(studies) >= 1
name = studies[0].study_name
study = optuna.load_study(study_name=name, storage=storage)

trials = study.get_trials(deepcopy=False)
print(f"Study: {name}")
print(f"Total trials: {len(trials)}")

def cell_key(t):
    # Params from either runtime suggestion or fixed_params (for enqueued trials)
    p = dict(t.params) if t.params else {}
    if not p:
        # Pre-enqueued WAITING/RUNNING trials may store params in system_attrs
        fp = (t.system_attrs or {}).get("fixed_params", {})
        if fp:
            p = dict(fp)
    return tuple(sorted(p.items()))

# State histogram
from collections import Counter
hist = Counter(t.state.name for t in trials)
print("State histogram:", dict(hist))

# Build a list of "evaluated" trials (those that actually ran or are still in flight)
# Collision rule in tune.py: `if key in seen` where seen = COMPLETE|PRUNED|FAIL.
# But we want to prove the colliding PRUNED matched a NON-collision prior trial.
# An "evaluation" = trial that actually ran training (has a value, or terminal non-collision state).
# Includes COMPLETE, FAIL, and PRUNED-with-value (real training that returned NaN/early-stopped).
# Excludes PRUNED-with-no-value (= collision dedup by our harness).
def actually_evaluated(t):
    if t.state == TrialState.COMPLETE:
        return True
    if t.state == TrialState.FAIL:
        return True
    if t.state == TrialState.PRUNED and t.value is not None:
        return True
    return False

evaluated = [t for t in trials if actually_evaluated(t)]
print(f"Real evaluations (COMPLETE + FAIL + PRUNED-with-value): {len(evaluated)}")

# Collisions in our harness: PRUNED with value=None and ~zero training time
collisions = [t for t in trials if t.state == TrialState.PRUNED and t.value is None]
print(f"Collisions (PRUNED, value=None): {len(collisions)}")
pruned = collisions  # rename for the rest of the script

# For each pruned trial, find an evaluated trial with same params completed *earlier*
unmatched = []
matched_by_complete = 0
matched_by_fail = 0
for pt in pruned:
    pkey = cell_key(pt)
    if not pkey:
        unmatched.append((pt.number, "PRUNED trial has empty params"))
        continue
    # When was the pruned trial closed?
    pt_close = pt.datetime_complete or pt.datetime_start
    candidates = []
    for et in evaluated:
        if cell_key(et) != pkey:
            continue
        et_close = et.datetime_complete or et.datetime_start
        if et_close is None or pt_close is None:
            candidates.append(et)
            continue
        if et_close <= pt_close:
            candidates.append(et)
    if not candidates:
        unmatched.append((pt.number, pkey))
    else:
        if any(c.state == TrialState.COMPLETE for c in candidates):
            matched_by_complete += 1
        else:
            matched_by_fail += 1

print(f"\nPRUNED trials matched by an earlier COMPLETE trial of identical params: {matched_by_complete}")
print(f"PRUNED trials matched by an earlier FAIL trial of identical params:     {matched_by_fail}")
print(f"PRUNED trials with NO earlier evaluation of same params:                {len(unmatched)}")

if unmatched:
    print("\nUnmatched PRUNED examples (would indicate real exploration loss):")
    for num, info in unmatched[:5]:
        print(f"  trial #{num}: {info}")
    sys.exit(1)
else:
    print("\nPROOF: every PRUNED (collision) trial matches an earlier evaluated trial with identical params.")
    print("Conclusion: no cell was skipped without being evaluated. Zero exploration loss.")
