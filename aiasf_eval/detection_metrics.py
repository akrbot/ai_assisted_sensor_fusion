"""Detection metrics for the reliability model (slide 29 / Ch. 8 claims).

    python3 aiasf_eval/detection_metrics.py [--pred ~/models/pilot_eval/predictions.csv]

Works on the 5-seed ensemble predictions written by pilot_eval/train_eval.py
(columns y_<s> = true log R label, mlp_<s> = predicted log R), test split.

A window of sensor s is DEGRADED when its true label exceeds
LOG_TAU = ln(1/tau), i.e. the oracle weight is below the gating threshold
tau = 0.2 used by the AI-assisted EKF. Reported per sensor:
  AUROC            ranking quality of predicted log R vs that truth
  decision match   fraction of windows where (pred > LOG_TAU) == (true > LOG_TAU)
  false alarms     fraction of windows BEFORE fault onset (healthy by
                   construction) where pred > LOG_TAU, over every test run
  fpr/tpr_vs_truth false/true positive rate against the label itself,
                   start-up transient (t_rel < --transient s) excluded
  latency          per faulted run whose label actually crosses: first
                   predicted crossing minus first true crossing (s)
"""

import argparse
import math
import os

import numpy as np
import pandas as pd

TAU = 0.2
LOG_TAU = math.log(1.0 / TAU)


def auroc(score, label):
    """Mann-Whitney AUROC, ties averaged."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = label.sum(), (~label).sum()
    if pos == 0 or neg == 0:
        return float('nan')
    ranks = pd.Series(score).rank(method='average').to_numpy()
    return (ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pred', default=os.path.expanduser('~/models/pilot_eval/predictions.csv'))
    p.add_argument('--split', default='test')
    p.add_argument('--transient', type=float, default=10.0,
                   help='FPR/TPR exclude windows with t_rel below this (start-up transient)')
    a = p.parse_args()
    d = pd.read_csv(a.pred, low_memory=False)
    d = d[d.split == a.split]
    rows = []
    for s in ('wheel', 'imu'):
        ok = d[f'y_{s}'].notna()
        y, yh = d.loc[ok, f'y_{s}'], d.loc[ok, f'mlp_{s}']
        truth, flag = y > LOG_TAU, yh > LOG_TAU
        pre = d[ok & (d.stamp < d.onset_stamp.fillna(np.inf))]
        fa = float((pre[f'mlp_{s}'] > LOG_TAU).mean()) if len(pre) else float('nan')
        lat = []
        for run, g in d[ok].groupby('run_id'):
            g = g.sort_values('stamp')
            tc = g.stamp[g[f'y_{s}'] > LOG_TAU]
            pc = g.stamp[g[f'mlp_{s}'] > LOG_TAU]
            if len(tc) and len(pc):
                lat.append((run, float(pc.iloc[0] - tc.iloc[0])))
        steady = ok & (d.t_rel > a.transient)
        ys, yhs = d.loc[steady, f'y_{s}'], d.loc[steady, f'mlp_{s}']
        fpr = float((yhs[ys <= LOG_TAU] > LOG_TAU).mean())
        tpr = float((yhs[ys > LOG_TAU] > LOG_TAU).mean())
        rows.append(dict(sensor=s, windows=int(ok.sum()), degraded=int(truth.sum()),
                         fpr_vs_truth=fpr, tpr_vs_truth=tpr,
                         auroc=auroc(yh, truth), decision_match=float((truth == flag).mean()),
                         false_alarm_pre_onset=fa, n_pre_onset=len(pre),
                         latency_s=';'.join(f'{r.split("__")[0]}/{r.split("__")[2]}:{v:+.1f}' for r, v in lat)))
    out = pd.DataFrame(rows)
    pd.set_option('display.width', 200)
    print(f'test split, threshold log R > ln(1/{TAU}) = {LOG_TAU:.3f}')
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
