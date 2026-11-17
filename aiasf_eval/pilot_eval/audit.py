"""Dataset audit for the assembled ekf_local/int pilot dataset."""
import json, os, sys
import numpy as np, pandas as pd

D = os.path.expanduser('~/datasets/assembled/ekf_local__int')
man = json.load(open(f'{D}/dataset_manifest.json'))
feats, labs, masks = man['feature_columns'], man['label_columns'], man['mask_columns']
out = {}

frames = {s: pd.read_csv(f'{D}/{s}.csv', low_memory=False) for s in ('train', 'val', 'test')}
print('stamp range sample:', frames['test'].groupby('run_id').stamp.agg(['min', 'max']).head(), sep='\n')

# 1. split hygiene
ids = {s: set(f.run_id) for s, f in frames.items()}
out['disjoint'] = all(not (ids[a] & ids[b]) for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')))
held = {tuple(c) for c in man['heldout_cells']}
tr = frames['train']
out['heldout_cells_in_train'] = int(sum(((tr.fault_family == f) & (tr.fault_magnitude_level == l)).sum() for f, l in held))

# 2. leakage
bad = [c for c in feats if c.startswith(('excluded_raw_cov_', 'diag_', 'fault_', 'label_', 'w_label_', 'log_label_')) or c in ('tick', 'stamp', 'run_id')]
out['forbidden_in_features'] = bad

# 3. completeness
for s, f in frames.items():
    X = f[feats].to_numpy(float)
    out[f'{s}_rows'] = len(f)
    out[f'{s}_runs'] = len(ids[s])
    out[f'{s}_nonfinite_features'] = int((~np.isfinite(X)).sum())
    out[f'{s}_label_coverage'] = [float(f[m].mean()) for m in masks]
    out[f'{s}_label_nan'] = [int(f[l].isna().sum()) for l in labs]
    out[f'{s}_presence'] = [float(f[c].mean()) for c in ('present_wheel', 'present_imu')]
    out[f'{s}_floored_frac'] = [float((f[l] == 0).mean()) for l in labs]
    const = [c for c in feats if f[c].std() == 0]
    out[f'{s}_constant_features'] = len(const)

# 4. per-run table: rows, duration, pre/post-onset label medians
allf = pd.concat(frames.values(), ignore_index=True)
rows = []
for rid, g in allf.groupby('run_id'):
    g = g.sort_values('stamp')
    t = g.stamp - g.stamp.min()
    on = g.onset_stamp.iloc[0]
    r = dict(run_id=rid, split=g.split.iloc[0], family=g.fault_family.iloc[0],
             level=int(g.fault_magnitude_level.iloc[0]), motion=g.motion_pattern.iloc[0],
             rows=len(g), dur=float(t.max()), onset=float(on) if pd.notna(on) else np.nan)
    if pd.notna(on):
        pre = g[(g.stamp >= on - 20) & (g.stamp < on)]
        post = g[g.stamp >= on + 5]
    else:  # clean run: synthetic onset at 40 s
        s0 = g.stamp.min()
        pre = g[(g.stamp >= s0 + 20) & (g.stamp < s0 + 40)]
        post = g[g.stamp >= s0 + 45]
    for l, n in zip(labs, ('wheel', 'imu')):
        r[f'{n}_pre'] = float(pre[l].median())
        r[f'{n}_post'] = float(post[l].median())
    rows.append(r)
runs = pd.DataFrame(rows).sort_values(['split', 'family', 'motion', 'level'])
pd.set_option('display.width', 200)
print(runs.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
runs.to_csv(os.path.join(os.path.dirname(__file__), 'audit_runs.csv'), index=False)

# 5. is there a learnable signal? univariate |spearman| of each feature vs each label (train)
def spearman(a, b):
    a = pd.Series(a).rank().to_numpy(); b = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(a, b)[0, 1])
top = {}
for l in labs:
    sc = {c: abs(spearman(tr[c], tr[l])) for c in feats if tr[c].std() > 0}
    top[l] = sorted(sc.items(), key=lambda kv: -kv[1])[:6]
out['top_univariate_spearman_train'] = top

# 6. rough independent-window count (4 s window, 0.2 s stride -> ~20 rows per independent window)
out['approx_independent_windows'] = {s: round(len(f) / 20) for s, f in frames.items()}

print(json.dumps(out, indent=1, default=str))
json.dump(out, open(os.path.join(os.path.dirname(__file__), 'audit.json'), 'w'), indent=1, default=str)
