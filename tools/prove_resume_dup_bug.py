"""Prove: across resume bursts, the same cell-key gets pre-enqueued multiple
times because already_enqueued reads t.params (empty for pre-enqueued WAITING)
instead of system_attrs.fixed_params."""
import optuna
from optuna.storages.journal import JournalFileBackend
from optuna.storages import JournalStorage
from collections import Counter, defaultdict

s = JournalStorage(JournalFileBackend(r'gat/optuna_runs/tolokers.log'))
study = optuna.load_study(study_name='tolokers', storage=s)

def true_params(t):
    """Get effective params: runtime params first, else fixed_params from system_attrs."""
    if t.params:
        return dict(t.params)
    fp = (t.system_attrs or {}).get('fixed_params', {}) if t.system_attrs else {}
    return dict(fp)

def cell_key(t):
    p = true_params(t)
    return tuple(sorted(p.items())) if p else None

trials = study.get_trials(deepcopy=False)

# Group enqueued trials by burst (sort by datetime_start which is set at enqueue)
# Pre-enqueued trials have very close datetime_start clusters per session.
enqueued = [t for t in trials if (t.system_attrs or {}).get('fixed_params')]
print(f"Total trials with fixed_params (= pre-enqueued): {len(enqueued)}")

key_counts = Counter(cell_key(t) for t in enqueued if cell_key(t))
dups = {k: c for k, c in key_counts.items() if c > 1}
print(f"\nUnique pre-enqueued cells: {len(key_counts)}")
print(f"Cells pre-enqueued MORE THAN ONCE: {len(dups)} (these are the bug-source duplicates)")
print(f"Total duplicate enqueues (excess): {sum(c - 1 for c in dups.values())}")

if dups:
    print("\nTop dup cells (enqueued N times across sessions):")
    for k, c in sorted(dups.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  x{c}: {dict(k)}")

# Now: how many of these dup enqueues actually became PRUNED collisions?
collisions = [t for t in trials if t.state.name == 'PRUNED' and t.value is None]
coll_keys = [cell_key(t) for t in collisions]
print(f"\nCollisions whose key was multi-enqueued: {sum(1 for k in coll_keys if k in dups)}/{len(collisions)}")
