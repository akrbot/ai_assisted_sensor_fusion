"""Train + evaluate the reliability MLP on the pilot dataset.

Five seeds of the frozen architecture, an ablation without the cross-sensor
features, and two non-learned / linear baselines. Everything is scored on the
test split, which holds out the highest fault magnitude (L3) of every family:
the model has never seen those runs nor that magnitude.
"""
import json, os, shutil, sys
import numpy as np, pandas as pd, torch

from aiasf_model.config import TrainConfig
from aiasf_model.data import load_all
from aiasf_model.train import train
from aiasf_model.evaluate import median_baseline
from aiasf_model.inference import predict_log_ratio, reliability_weight

D = os.path.expanduser('~/datasets/assembled/ekf_local__int')
OUT = os.path.expanduser('~/models/pilot_eval')
SCR = os.path.dirname(os.path.abspath(__file__))
SEEDS = [0, 1, 2, 3, 4]
SENSORS = ['wheel', 'imu']
os.makedirs(OUT, exist_ok=True)


def ablated_dataset():
    """Copy of the dataset with the cross-sensor xcheck features neutralised
    (set to their train mean -> exactly 0 after standardisation)."""
    dst = os.path.join(SCR, 'ds_no_xcheck')
    if os.path.exists(dst):
        return dst
    os.makedirs(dst)
    for f in ('dataset_manifest.json', 'standardization.json', 'splits.json'):
        shutil.copy(os.path.join(D, f), dst)
    stats = json.load(open(os.path.join(D, 'standardization.json')))
    for s in ('train', 'val', 'test'):
        df = pd.read_csv(os.path.join(D, f'{s}.csv'), low_memory=False)
        for c in df.columns:
            if c.startswith('xcheck_'):
                df[c] = stats['mean'][c]
        df.to_csv(os.path.join(dst, f'{s}.csv'), index=False)
    return dst


def ridge_fit(X, Y, M, lam):
    W = []
    Xa = np.hstack([X, np.ones((len(X), 1))])
    for h in range(Y.shape[1]):
        m = M[:, h] > 0
        A = Xa[m]; y = Y[m, h]
        reg = lam * np.eye(A.shape[1]); reg[-1, -1] = 0
        W.append(np.linalg.solve(A.T @ A + reg, A.T @ y))
    return np.stack(W, 1)


def ridge_pred(X, W):
    return np.hstack([X, np.ones((len(X), 1))]) @ W


def metrics(pred, y, m):
    r = {}
    for h, s in enumerate(SENSORS):
        k = m[:, h] > 0
        e = pred[k, h] - y[k, h]
        sst = ((y[k, h] - y[k, h].mean()) ** 2).sum()
        rp = pd.Series(pred[k, h]).rank().to_numpy(); ry = pd.Series(y[k, h]).rank().to_numpy()
        r[s] = dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                    r2=float(1 - (e ** 2).sum() / sst) if sst > 0 else float('nan'),
                    spearman=float(np.corrcoef(rp, ry)[0, 1]))
    return r


def auroc(neg, pos):
    """P(score_pos > score_neg), ties count half — Mann-Whitney."""
    neg, pos = np.asarray(neg), np.asarray(pos)
    if len(neg) == 0 or len(pos) == 0:
        return float('nan')
    allv = np.concatenate([neg, pos])
    ranks = pd.Series(allv).rank().to_numpy()
    rp = ranks[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


contract, splits = load_all(D)
meta = {s: splits[s].meta.copy() for s in splits}
stamp = {s: pd.read_csv(os.path.join(D, f'{s}.csv'), usecols=['stamp'])['stamp'].to_numpy() for s in splits}

preds = {}          # method -> split -> (N, 2)
histories = {}      # variant -> list of per-seed history
for variant, dset in (('mlp', D), ('mlp_no_xcheck', ablated_dataset())):
    histories[variant] = []
    _, vsplits = load_all(dset)
    for seed in SEEDS:
        cfg = TrainConfig(seed=seed)
        out_dir = os.path.join(OUT, variant, f'seed{seed}')
        model, _, hist = train(dset, out_dir, config=cfg, quiet=True)
        histories[variant].append(hist)
        for s in splits:
            preds.setdefault(f'{variant}_s{seed}', {})[s] = predict_log_ratio(model, vsplits[s].x)
        be = min(hist, key=lambda h: h['val_loss'])
        print(f'{variant:<14} seed {seed}: best epoch {be["epoch"]:>3}  val {be["val_loss"]:.4f}  ({len(hist)} epochs)', flush=True)
    for s in splits:
        preds.setdefault(variant, {})[s] = np.mean([preds[f'{variant}_s{k}'][s] for k in SEEDS], 0)

# baselines
base = median_baseline(splits['train'])
preds['median'] = {s: np.broadcast_to(base, splits[s].y.shape).copy() for s in splits}
Xtr, Ytr, Mtr = (splits['train'].x.numpy(), splits['train'].y.numpy(), splits['train'].mask.numpy())
best = None
for lam in (0.1, 1, 10, 100, 1000):
    W = ridge_fit(Xtr, Ytr, Mtr, lam)
    v = metrics(ridge_pred(splits['val'].x.numpy(), W), splits['val'].y.numpy(), splits['val'].mask.numpy())
    score = np.mean([v[s]['mae'] for s in SENSORS])
    if best is None or score < best[0]:
        best = (score, lam, W)
print('ridge lambda', best[1])
preds['ridge'] = {s: ridge_pred(splits[s].x.numpy(), best[2]) for s in splits}

# metrics per method / split, plus per-seed spread for the MLPs
report = {'ridge_lambda': best[1], 'median_baseline': base.tolist(), 'seeds': SEEDS, 'methods': {}}
for method in ('median', 'ridge', 'mlp_no_xcheck', 'mlp'):
    report['methods'][method] = {}
    for s in splits:
        y, m = splits[s].y.numpy(), splits[s].mask.numpy()
        entry = {'ensemble': metrics(preds[method][s], y, m)}
        if method.startswith('mlp'):
            per = [metrics(preds[f'{method}_s{k}'][s], y, m) for k in SEEDS]
            entry['per_seed'] = {h: {k: [p[h][k] for p in per] for k in ('mae', 'rmse', 'r2', 'spearman')} for h in SENSORS}
        report['methods'][method][s] = entry
        # by motion on test
        if s == 'test':
            for mot in ('straight', 'figure8'):
                k = (meta[s].motion_pattern == mot).to_numpy()
                entry[f'motion_{mot}'] = metrics(preds[method][s][k], y[k], m[k])

# per-window prediction dump (ensemble + seed-0) for plotting
rows = []
for s in splits:
    df = meta[s].copy()
    df['stamp'] = stamp[s]
    for h, sensor in enumerate(SENSORS):
        df[f'y_{sensor}'] = np.where(splits[s].mask.numpy()[:, h] > 0, splits[s].y.numpy()[:, h], np.nan)
        for method in ('median', 'ridge', 'mlp_no_xcheck', 'mlp'):
            df[f'{method}_{sensor}'] = preds[method][s][:, h]
        df[f'mlp_std_{sensor}'] = np.std([preds[f'mlp_s{k}'][s][:, h] for k in SEEDS], 0)
    rows.append(df)
P = pd.concat(rows, ignore_index=True)
P['t'] = P.groupby('run_id').stamp.transform(lambda v: v - v.min())
P['rel'] = P.stamp - P.onset_stamp          # seconds since onset (NaN on clean runs)
P.to_csv(os.path.join(OUT, 'predictions.csv'), index=False)

# ---- detection: does the right head rise, and only the right head?
SENSOR_OF_FAMILY = {'wheel_bias': 'wheel', 'imu_gyro_bias': 'imu'}
clean_tr = P[(P.split == 'train') & (P.fault_family == 'clean')]
det = {'threshold_def': '99th percentile of the ensemble prediction on TRAIN clean runs', 'heads': {}}
for sensor in SENSORS:
    tau = float(np.percentile(clean_tr[f'mlp_{sensor}'], 99))
    d = {'tau': tau}
    # FPR on never-trained clean data: val clean run + pre-onset of every test run
    clean_eval = pd.concat([P[(P.split == 'val') & (P.fault_family == 'clean')],
                            P[(P.split == 'test') & (P.rel < 0) & (P.rel > -30)]])
    d['fpr_clean_heldout'] = float((clean_eval[f'mlp_{sensor}'] > tau).mean())
    d['runs'] = {}
    for rid, g in P[P.split == 'test'].groupby('run_id'):
        g = g.sort_values('stamp')
        pre = g[(g.rel < 0) & (g.rel > -30)]
        post = g[g.rel >= 5]
        target = SENSOR_OF_FAMILY[g.fault_family.iloc[0]] == sensor
        above = (g[f'mlp_{sensor}'] > tau).to_numpy()
        # latency: first post-onset tick starting 5 consecutive (1 s) above-threshold windows
        lat = None
        idx = np.where(g.rel.to_numpy() >= 0)[0]
        for i in idx:
            if i + 5 <= len(above) and above[i:i + 5].all():
                lat = float(g.rel.iloc[i]); break
        d['runs'][rid] = dict(
            faulted_sensor=target, motion=g.motion_pattern.iloc[0],
            auroc_pre_vs_post=auroc(pre[f'mlp_{sensor}'], post[f'mlp_{sensor}']),
            label_auroc_pre_vs_post=auroc(pre[f'y_{sensor}'].dropna(), post[f'y_{sensor}'].dropna()),
            frac_post_above=float((post[f'mlp_{sensor}'] > tau).mean()),
            frac_pre_above=float((pre[f'mlp_{sensor}'] > tau).mean()),
            latency_s=lat,
            pred_pre_median=float(pre[f'mlp_{sensor}'].median()), pred_post_median=float(post[f'mlp_{sensor}'].median()),
            true_pre_median=float(pre[f'y_{sensor}'].median()), true_post_median=float(post[f'y_{sensor}'].median()))
    det['heads'][sensor] = d
report['detection'] = det

# ---- magnitude response: post-onset median true vs predicted per (family, motion, level)
mag = []
for (fam, mot, lvl), g in P.groupby(['fault_family', 'motion_pattern', 'fault_magnitude_level']):
    post = g[g.rel >= 5] if fam != 'clean' else g[g.t >= 45]
    for sensor in SENSORS:
        mag.append(dict(family=fam, motion=mot, level=int(lvl), sensor=sensor, split=','.join(sorted(g.split.unique())),
                        true=float(post[f'y_{sensor}'].median()), mlp=float(post[f'mlp_{sensor}'].median()),
                        ridge=float(post[f'ridge_{sensor}'].median())))
report['magnitude_response'] = mag

json.dump(report, open(os.path.join(OUT, 'report.json'), 'w'), indent=1)
json.dump({v: [[{k: h[k] for k in ('epoch', 'train_loss', 'val_loss')} for h in hs] for hs in histories[v]]
           for v in histories}, open(os.path.join(OUT, 'histories.json'), 'w'))

# ---- console summary
print('\nTEST (held-out L3 runs) — log-space, ensemble of 5 seeds')
print(f'{"method":<15}{"head":<7}{"MAE":>8}{"RMSE":>8}{"R2":>8}{"rho":>8}')
for method in ('median', 'ridge', 'mlp_no_xcheck', 'mlp'):
    for sensor in SENSORS:
        e = report['methods'][method]['test']['ensemble'][sensor]
        print(f'{method:<15}{sensor:<7}{e["mae"]:>8.3f}{e["rmse"]:>8.3f}{e["r2"]:>8.3f}{e["spearman"]:>8.3f}')
for method in ('mlp', 'mlp_no_xcheck'):
    for sensor in SENSORS:
        ps = report['methods'][method]['test']['per_seed'][sensor]
        print(f'{method} {sensor} per-seed MAE {np.mean(ps["mae"]):.3f} ± {np.std(ps["mae"]):.3f}   R2 {np.mean(ps["r2"]):.3f} ± {np.std(ps["r2"]):.3f}')
print('\nby motion (test, mlp vs ridge vs median MAE)')
for mot in ('straight', 'figure8'):
    for sensor in SENSORS:
        vals = [report['methods'][m]['test'][f'motion_{mot}'][sensor]['mae'] for m in ('median', 'ridge', 'mlp')]
        r2 = report['methods']['mlp']['test'][f'motion_{mot}'][sensor]['r2']
        print(f'  {mot:<9}{sensor:<6} median {vals[0]:.3f}  ridge {vals[1]:.3f}  mlp {vals[2]:.3f}  (mlp R2 {r2:.3f})')
print('\ndetection')
for sensor, d in det['heads'].items():
    print(f' head {sensor}: tau={d["tau"]:.3f}  FPR(held-out clean)={d["fpr_clean_heldout"]:.3f}')
    for rid, r in d['runs'].items():
        print(f'   {rid:<38} target={str(r["faulted_sensor"]):<5} AUROC={r["auroc_pre_vs_post"]:.3f} (label {r["label_auroc_pre_vs_post"]:.3f})'
              f'  post>tau={r["frac_post_above"]:.2f} pre>tau={r["frac_pre_above"]:.2f}  lat={r["latency_s"]}'
              f'  pred {r["pred_pre_median"]:.2f}->{r["pred_post_median"]:.2f}  true {r["true_pre_median"]:.2f}->{r["true_post_median"]:.2f}')
print('\nmagnitude response (post-onset medians)')
print(pd.DataFrame(mag).to_string(index=False, float_format=lambda v: f'{v:.2f}'))
