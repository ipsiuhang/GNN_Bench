"""Quick winner analysis: which model wins at which dataset."""
import pandas as pd
from pathlib import Path

ROOT = Path('.')
MODELS = ['gcn', 'gat', 'sage']
homo = pd.read_csv('scripts/homophily_homo.csv').set_index('dataset')

acc = {}
for m in MODELS:
    df = pd.read_csv(f'{m}/optuna_runs/phase_b/summary.csv')
    best = df.loc[df.groupby('dataset')['val_mean'].idxmax()].set_index('dataset')['test_mean']
    acc[m] = best

acc_df = pd.DataFrame(acc)
acc_df['winner'] = acc_df.idxmax(axis=1)
acc_df = acc_df.join(homo[['H_adj']])

print(f"{'Dataset':<20} {'GCN':>8} {'GAT':>8} {'SAGE':>8} {'Winner':>8} {'H_adj':>8}")
print("-" * 60)
for ds in acc_df.index:
    row = acc_df.loc[ds]
    print(f"{ds:<20} {row['gcn']*100:>7.1f} {row['gat']*100:>7.1f} {row['sage']*100:>7.1f} {row['winner']:>8} {row['H_adj']:>8.3f}")

print()
homophilic = acc_df[acc_df['H_adj'] > 0.3]
heterophilic = acc_df[acc_df['H_adj'] <= 0.3]
print(f"Homophilic (H_adj > 0.3): {len(homophilic)} datasets")
print(homophilic['winner'].value_counts().to_string())
print(f"\nHeterophilic (H_adj <= 0.3): {len(heterophilic)} datasets")
print(heterophilic['winner'].value_counts().to_string())
