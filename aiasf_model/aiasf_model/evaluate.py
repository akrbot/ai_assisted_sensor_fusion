"""Per-sensor error against a predict-the-train-median baseline.

This is T9's acceptance bar (`MVP_EXECUTION_PLAN.md` §6): "beats a
predict-the-train-median baseline on held-out runs". The module is written here
because it shares `data.py` and is small; T9 runs it across the four
{local, global} x {int, noint} variants.

MAE and RMSE are reported in LOG SPACE, which is the space the model is trained
in and the space in which the heads are comparable (§3.1 — the target is a
dimensionless ratio to that sensor's own R_base, so a wheel error and a GPS
error mean the same thing despite m^2 vs rad^2 units).

The baseline is deliberately the median of the TRAIN split, not of the split
being scored: a baseline allowed to see the test labels is not a baseline. It
is a strong one here — after the §7 Decision-1 flooring a large fraction of
targets sit at exactly 0 — and that is the point of measuring against it.
"""

import argparse
import json
import os

import numpy as np
import torch

from . import check_environment
from .config import TrainConfig
from .data import load_all
from .model import ReliabilityMLP


def masked_stats(pred, target, mask):
    """MAE and RMSE over unmasked entries, per head."""
    pred, target = np.asarray(pred, float), np.asarray(target, float)
    mask = np.asarray(mask, float)
    n = mask.sum(axis=0)
    err = (pred - target) * mask
    with np.errstate(invalid='ignore', divide='ignore'):
        mae = np.abs(err).sum(axis=0) / n
        rmse = np.sqrt((err ** 2).sum(axis=0) / n)
    return mae, rmse, n


def median_baseline(train_split):
    """Per-head median of the usable TRAIN labels."""
    y = train_split.y.numpy()
    m = train_split.mask.numpy().astype(bool)
    return np.array([
        float(np.median(y[m[:, i], i])) if m[:, i].any() else 0.0
        for i in range(y.shape[1])
    ])


def load_checkpoint(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    config = TrainConfig(**ckpt['config'])
    model = ReliabilityMLP.from_config(config)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt


def evaluate(dataset_dir, checkpoint_path, fmt='csv', quiet=False):
    contract, splits = load_all(dataset_dir, fmt=fmt)
    model, ckpt = load_checkpoint(checkpoint_path)

    if list(ckpt['feature_columns']) != list(contract.feature_columns):
        raise ValueError(
            'checkpoint feature_columns differ from this dataset\'s — the '
            'model was trained on a different variant, and the mu/sigma would '
            'be applied to the wrong columns (§2.5)')

    baseline = median_baseline(splits['train'])
    sensors = contract.sensors
    report = {'sensors': sensors,
              'baseline_median': baseline.tolist(),
              'splits': {}}

    for name, split in splits.items():
        with torch.no_grad():
            pred = model(split.x).numpy()
        target, mask = split.y.numpy(), split.mask.numpy()
        mae, rmse, n = masked_stats(pred, target, mask)
        b_mae, b_rmse, _ = masked_stats(
            np.broadcast_to(baseline, target.shape), target, mask)
        report['splits'][name] = {
            'rows': int(len(split)),
            'labelled': n.tolist(),
            'model': {'mae': mae.tolist(), 'rmse': rmse.tolist()},
            'baseline': {'mae': b_mae.tolist(), 'rmse': b_rmse.tolist()},
        }

    if not quiet:
        print(f'dataset    {dataset_dir}')
        print(f'checkpoint {checkpoint_path} '
              f'(best epoch {ckpt.get("best_epoch")})')
        print(f'baseline   predict-the-train-median = '
              + ', '.join(f'{s}={v:.4f}' for s, v in zip(sensors, baseline)))
        print()
        header = f'{"split":<7}{"sensor":<8}{"MAE":>10}{"base MAE":>11}' \
                 f'{"RMSE":>10}{"base RMSE":>11}   verdict'
        print(header)
        print('-' * len(header))
        for name in ('train', 'val', 'test'):
            r = report['splits'][name]
            for i, sensor in enumerate(sensors):
                mae, bmae = r['model']['mae'][i], r['baseline']['mae'][i]
                rmse, brmse = r['model']['rmse'][i], r['baseline']['rmse'][i]
                verdict = 'beats' if mae < bmae else 'LOSES TO'
                print(f'{name:<7}{sensor:<8}{mae:>10.4f}{bmae:>11.4f}'
                      f'{rmse:>10.4f}{brmse:>11.4f}   {verdict} baseline')
        print()
    return report


def main(argv=None):
    check_environment()
    p = argparse.ArgumentParser(
        description='Per-sensor MAE/RMSE vs a predict-the-train-median baseline.')
    p.add_argument('--dataset', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--format', default='csv', choices=('csv', 'parquet'))
    p.add_argument('--json-out', default=None,
                   help='also write the report as JSON')
    args = p.parse_args(argv)
    report = evaluate(args.dataset, args.checkpoint, fmt=args.format)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)),
                    exist_ok=True)
        with open(args.json_out, 'w') as f:
            json.dump(report, f, indent=2)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
