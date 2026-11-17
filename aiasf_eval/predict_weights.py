"""Per-tick reliability weights for one run, from its exported feature CSV.

Runs in the aiasf_model venv (torch + numpy>=1.22), NOT the ROS python:

    env -u PYTHONPATH aiasf_model/.venv/bin/python aiasf_eval/predict_weights.py \
        --csv ~/datasets_eval/<run>__ekf_local__int.csv --out <run>__weights.csv

Input: the exporter's per-(tick, sensor) CSV for the ekf_local/int variant. Its
filter-internal features (nu_mean, nu_var) come from the fixed-R reference EKF
replay inside the exporter, which is exactly the "monitor" filter of the
AI-assisted pipeline: monitor EKF -> features -> model -> adaptive EKF.

Every window ends at its tick stamp and uses only data <= that stamp, so the
weight produced at stamp t is causal and applies to measurements in
(t, t + stride].

Output CSV: stamp, logR_<s>, w_<s> for s in the model's sensors, where the
log ratio is the mean over the ensemble members (pilot_eval/mlp/seed0..4, the
same 5-seed ensemble that produced slide 27's MAE table) and
w = clip(exp(-logR), 0.05, 1) — aiasf_model.inference.reliability_weight.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'aiasf_dataset'))
sys.path.insert(0, os.path.join(HERE, '..', 'aiasf_model'))

from aiasf_dataset.assemble import pivot_run  # noqa: E402
from aiasf_model.evaluate import load_checkpoint  # noqa: E402
from aiasf_model.inference import predict_log_ratio, reliability_weight  # noqa: E402

DEFAULT_ENSEMBLE = os.path.expanduser('~/models/pilot_eval/mlp')
DEFAULT_STATS = os.path.expanduser(
    '~/datasets/assembled/ekf_local__int/standardization.json')


def build_inputs(csv_path, feature_columns, stats):
    raw = pd.read_csv(csv_path, low_memory=False)
    piv, _ = pivot_run(raw)
    piv = piv.sort_values('stamp').reset_index(drop=True)
    missing = [c for c in feature_columns if c not in piv.columns]
    for c in missing:            # a sensor that never published: absent block
        piv[c] = 0.0
    frame = piv.copy()
    for col, mu in stats['mean'].items():
        if col in frame.columns:
            frame[col] = (frame[col].astype(float) - mu) / stats['std'][col]
    x = frame[feature_columns].to_numpy(dtype=np.float64)
    n_bad = int((~np.isfinite(x)).sum())
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return piv['stamp'].to_numpy(dtype=float), x, missing, n_bad


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--csv', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--ensemble-dir', default=DEFAULT_ENSEMBLE)
    p.add_argument('--stats', default=DEFAULT_STATS)
    a = p.parse_args()

    import torch
    stats = json.load(open(a.stats))
    ckpts = sorted(glob.glob(os.path.join(a.ensemble_dir, 'seed*', 'checkpoint.pt')))
    if not ckpts:
        sys.exit(f'no checkpoints under {a.ensemble_dir}')

    preds, sensors, cols = [], None, None
    for path in ckpts:
        model, ckpt = load_checkpoint(path)
        if cols is None:
            cols = list(ckpt['feature_columns'])
            sensors = list(ckpt['config']['sensors'])
            stamp, x, missing, n_bad = build_inputs(a.csv, cols, stats)
        elif list(ckpt['feature_columns']) != cols:
            sys.exit(f'{path}: feature columns differ from the first member')
        preds.append(predict_log_ratio(model, torch.tensor(x, dtype=torch.float32)))
    log_r = np.mean(preds, axis=0)

    out = pd.DataFrame({'stamp': stamp})
    for j, s in enumerate(sensors):
        out[f'logR_{s}'] = log_r[:, j]
        out[f'w_{s}'] = reliability_weight(log_r[:, j])
    out.to_csv(a.out, index=False)
    print(f'{os.path.basename(a.csv)}: {len(out)} ticks, {len(ckpts)} members, '
          f'absent cols {len(missing)}, non-finite cells {n_bad}; '
          + ', '.join(f'w_{s} min {out[f"w_{s}"].min():.2f} '
                      f'mean {out[f"w_{s}"].mean():.2f}' for s in sensors))


if __name__ == '__main__':
    main()
