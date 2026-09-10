#!/usr/bin/env python3
"""Derive the five `default_*_cov` values from clean (fault-free) runs.

`R_base` is the denominator of every training target: the label is
`mean(residual^2) / R_base`, so these five numbers set the entire label scale.
Neither `ekf_local.yaml` nor `ekf_global.yaml` declares them, so both the
filters and the exporter fall back to the hardcoded 1e-3 / 1e-2 in
`ekf_replay.py` -- and the T5 pilot measured the consequence: a clean wheel
label of 50-115x "nominal", which leaves an 8x change in fault magnitude
moving the label by ~7% (MVP_EXECUTION_PLAN.md 5).

The right value is empirical, not a datasheet number. `R_base` normalizes the
residual against GROUND TRUTH, which carries model error and discretization on
top of raw sensor noise, so it is legitimately larger than the sensor's own
sigma^2. This tool measures it from runs with no injected fault.

THE AGGREGATION IS FORCED, not a choice. The pooled per-sensor label is
`mean_i(residual_i^2 / R_base_cat)` over the components i of a category. For a
clean run to score exactly 1.0, `R_base_cat` must be the *mean* of those
components' clean MSEs. Hence: median over time within a component (robust to
transients), then mean across the components sharing a category.

  ros2 run aiasf_dataset calibrate_r_base \
      --csv '~/datasets/clean__*__ekf_local__int.csv' \
      --ekf-config <...>/ekf_local.yaml
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from . import ekf_replay
from .r_base_model import RBaseModel, fit_component
from .export_run import _SENSOR_NAME, _sensor_definitions, enumerate_components

# The five categories, in the order the YAML declares them.
CATEGORIES = ('pose', 'twist', 'orient', 'avel', 'accel')
PARAM_OF = {c: f'default_{c}_cov' for c in CATEGORIES}

# Runs open with a startup transient -- the label peaks ~2x over the first
# ~30 s while the filter and the motion settle, then decays. Calibrating
# against that would bake the transient into the baseline.
DEFAULT_SKIP_SEC = 30.0

# Within one category a single covariance serves every component, so if two
# components' clean MSEs differ by more than this the single value fits
# neither and the config layout itself is the limitation. Worth saying out
# loud rather than silently averaging.
SPREAD_WARN_RATIO = 10.0


def component_catalog(ekf_yaml_path):
    """[(sensor_name, component, category)] for one EKF config."""
    params = ekf_replay.load_ekf_params(ekf_yaml_path)
    out = []
    for sensor in _sensor_definitions(params):
        name = _SENSOR_NAME[sensor['sensor_id']]
        for comp, _state_idx, category in enumerate_components(
                sensor['config'], sensor['kind']):
            out.append((name, comp, category))
    return out


def collect(csv_paths, catalog, skip_sec=DEFAULT_SKIP_SEC):
    """Per component: the clean windowed MSEs and their window mean omega^2.

    Both are needed: the MSE alone gives a constant, and the T5 clean runs show
    a constant cannot work. Pairing each MSE with the ground-truth yaw-rate
    power over the SAME window is what makes the conditioned fit possible.
    """
    samples, omegas = {}, {}
    used = []
    for path in csv_paths:
        df = pd.read_csv(path)
        if 'stamp' not in df.columns:
            continue
        df = df[df['stamp'] >= df['stamp'].min() + skip_sec]
        used.append(path)
        for sensor, comp, _cat in catalog:
            col = f'label_R_win_{sensor}_{comp}'
            if col not in df.columns:
                continue
            omega_col = f'diag_gt_yawrate_sq_{sensor}_{comp}'
            values = df[col].to_numpy(dtype=float)
            if omega_col in df.columns:
                omega = df[omega_col].to_numpy(dtype=float)
            else:
                omega = np.full_like(values, np.nan)
            ok = np.isfinite(values)
            if ok.any():
                samples.setdefault((sensor, comp), []).append(values[ok])
                omegas.setdefault((sensor, comp), []).append(omega[ok])
    return ({k: np.concatenate(v) for k, v in samples.items()},
            {k: np.concatenate(v) for k, v in omegas.items()},
            used)


def calibrate(samples, catalog):
    """Per-component medians, then the forced per-category mean."""
    per_component = {}
    for sensor, comp, category in catalog:
        values = samples.get((sensor, comp))
        if values is None or not values.size:
            continue
        per_component[(sensor, comp)] = {
            'category': category,
            'median_mse': float(np.median(values)),
            'n': int(values.size),
        }

    per_category = {}
    for category in CATEGORIES:
        members = {k: v for k, v in per_component.items()
                   if v['category'] == category}
        if not members:
            continue
        medians = [v['median_mse'] for v in members.values()]
        value = float(np.mean(medians))
        spread = max(medians) / min(medians) if min(medians) > 0 else float('inf')
        per_category[category] = {
            'value': value,
            'components': {f'{s}_{c}': v['median_mse']
                           for (s, c), v in members.items()},
            'spread_ratio': spread,
        }
    return per_component, per_category


def fit_model(samples, omegas, catalog, used):
    """Fit R_base = a + b * mean(omega^2) per component."""
    coeffs, report = {}, {}
    for sensor, comp, category in catalog:
        key = f'{sensor}_{comp}'
        mse, omega_sq = samples.get((sensor, comp)), omegas.get((sensor, comp))
        if mse is None or omega_sq is None or not np.isfinite(omega_sq).any():
            continue
        a, b = fit_component(mse, omega_sq)
        coeffs[key] = (a, b)
        pred = a + b * omega_sq
        finite = np.isfinite(pred) & (pred > 0) & np.isfinite(mse)
        ratio = mse[finite] / pred[finite]
        report[key] = {
            'category': category, 'a': a, 'b': b, 'n': int(mse.size),
            # Median clean ratio: 1.0 is the whole point of the exercise.
            'clean_ratio_median': float(np.median(ratio)) if ratio.size else float('nan'),
            'clean_ratio_p90': float(np.quantile(ratio, 0.9)) if ratio.size else float('nan'),
        }
    model = RBaseModel(coeffs, meta={'fitted_on': used,
                                      'conditioning': 'ground-truth yaw rate^2'})
    return model, report


def render_model(report):
    print('\nmotion-conditioned fit:  R_base = a + b * mean(gt_yawrate^2)\n')
    print(f'{"component":<14} {"category":<8} {"a (floor)":>12} {"b (slope)":>12} '
          f'{"clean ratio":>12} {"p90":>8}')
    print('-' * 78)
    for key, r in sorted(report.items()):
        print(f'{key:<14} {r["category"]:<8} {r["a"]:>12.4e} {r["b"]:>12.4e} '
              f'{r["clean_ratio_median"]:>12.3f} {r["clean_ratio_p90"]:>8.2f}')
    print('\nclean ratio is the median clean-run label under this model; '
          '1.0 means calibrated.\n')


def render(per_category, current, used, ekf_yaml_path):
    print(f'\ncalibrated against {len(used)} clean run CSV(s)')
    print(f'ekf config: {ekf_yaml_path}\n')
    print(f'{"category":<9} {"current":>10} {"calibrated":>13} {"factor":>9}   components')
    print('-' * 78)
    for category in CATEGORIES:
        entry = per_category.get(category)
        if entry is None:
            print(f'{category:<9} {current[category]:>10.3e} '
                  f'{"— unused —":>13} {"":>9}   (no fused component)')
            continue
        factor = entry['value'] / current[category]
        comps = ', '.join(f'{k}={v:.3e}'
                          for k, v in sorted(entry['components'].items()))
        print(f'{category:<9} {current[category]:>10.3e} {entry["value"]:>13.3e} '
              f'{factor:>8.1f}x   {comps}')
        if entry['spread_ratio'] > SPREAD_WARN_RATIO:
            print(f'{"":<9} {"":>10} {"":>13} {"":>9}   '
                  f'WARNING: components differ by {entry["spread_ratio"]:.0f}x '
                  f'— one covariance cannot serve both')

    print('\npaste into the ros__parameters block of the EKF yaml:\n')
    for category in CATEGORIES:
        entry = per_category.get(category)
        if entry is not None:
            print(f'    {PARAM_OF[category]}: {entry["value"]:.6g}')
    print()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', action='append', required=True,
                   help='clean-run CSV path or glob (repeatable)')
    p.add_argument('--ekf-config', required=True)
    p.add_argument('--skip-sec', type=float, default=DEFAULT_SKIP_SEC,
                   help='discard this much startup transient from each run')
    p.add_argument('--out', default=None, help='also write the result as JSON')
    p.add_argument('--model-out', default=None,
                   help='fit the motion-conditioned per-component R_base and '
                        'write it here, for export_bag_to_csv --r-base-model')
    args = p.parse_args(argv)

    paths = sorted({q for pattern in args.csv
                    for q in glob.glob(os.path.expanduser(pattern))})
    if not paths:
        raise SystemExit(f'no CSVs matched {args.csv}')

    ekf_yaml = os.path.expanduser(args.ekf_config)
    catalog = component_catalog(ekf_yaml)
    current = ekf_replay.default_covariances(ekf_replay.load_ekf_params(ekf_yaml))

    samples, omegas, used = collect(paths, catalog, args.skip_sec)
    if not samples:
        raise SystemExit('no label_R_win_* columns found in the given CSVs')
    per_component, per_category = calibrate(samples, catalog)
    render(per_category, current, used, ekf_yaml)

    model = report = None
    if args.model_out:
        model, report = fit_model(samples, omegas, catalog, used)
        if not report:
            raise SystemExit(
                'no diag_gt_yawrate_sq_* columns in these CSVs — re-export '
                'them with a build that emits the conditioning variable')
        render_model(report)
        model.save(args.model_out)
        print(f'wrote {args.model_out}')

    if args.out:
        with open(os.path.expanduser(args.out), 'w') as f:
            json.dump({
                'ekf_config': ekf_yaml,
                'skip_sec': args.skip_sec,
                'runs': used,
                'current': current,
                'calibrated': {k: v['value'] for k, v in per_category.items()},
                'per_category': per_category,
                'per_component': {f'{s}_{c}': v
                                  for (s, c), v in per_component.items()},
            }, f, indent=2)
        print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
