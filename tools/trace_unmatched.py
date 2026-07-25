"""Trace history of the 4 unmatched PRUNED cells."""
import optuna
from optuna.storages.journal import JournalFileBackend
from optuna.storages import JournalStorage
from optuna.trial import TrialState

s = JournalStorage(JournalFileBackend(r'gat/optuna_runs/tolokers.log'))
study = optuna.load_study(study_name='tolokers', storage=s)

unmatched_keys = [
    (('dropout', 0.9), ('heads', 8), ('hidden_dim', 512), ('lr', 0.0001), ('num_layers', 3), ('weight_decay', 0.001)),
    (('dropout', 0.9), ('heads', 8), ('hidden_dim', 256), ('lr', 0.01), ('num_layers', 3), ('weight_decay', 1e-05)),
]

def cell_key(t):
    p = dict(t.params) if t.params else dict((t.system_attrs or {}).get('fixed_params', {}))
    return tuple(sorted(p.items()))

all_trials = study.get_trials(deepcopy=False)
for key in unmatched_keys:
    print(f'=== Key: {dict(key)} ===')
    matches = [t for t in all_trials if cell_key(t) == key]
    print(f'  Trials with this key: {len(matches)}')
    for t in sorted(matches, key=lambda x: x.number):
        ds = t.datetime_start.isoformat() if t.datetime_start else None
        dc = t.datetime_complete.isoformat() if t.datetime_complete else None
        err = (t.user_attrs or {}).get('error_type')
        print(f'    #{t.number:3d} state={t.state.name:9s} start={ds} done={dc} value={t.value} err={err}')
    print()
