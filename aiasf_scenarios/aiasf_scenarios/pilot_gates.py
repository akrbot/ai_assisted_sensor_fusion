#!/usr/bin/env python3
"""T5 pilot gates: is the collection pipeline trustworthy enough for T6?

No run with an injected fault had ever been exported before this runner
existed, so the fault-state and onset-labeling paths were entirely unexercised
(MVP_EXECUTION_PLAN.md 3). These are the checks that decide whether to spend
three hours on the full matrix, run against the pilot's CSVs:

  1. onset      -- fault_<node>_<param>__active flips within ~1 s of the
                   sim time the driver actually applied it
  2. response   -- label_R_win_<sensor> rises after onset
  3. monotonic  -- median log_label_R_win_<sensor> strictly increases across
                   the three magnitude levels. THE decisive gate: it can only
                   pass if labels, residuals, ground-truth alignment and
                   injection are all wired correctly at once
  4. excluded   -- excluded_raw_cov_* present in the CSV, absent from the
                   manifest's `features` list

Gate 5 from the plan (assembler yields disjoint train/test run_ids) needs T7
and is deliberately not checked here.

  ros2 run aiasf_scenarios check_pilot --family wheel_bias --family imu_gyro_bias \
      --motion figure8
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from .matrix import load_matrix, select
from .run_matrix import default_matrix_path
from .run_scenario import DEFAULT_BAG_ROOT, DEFAULT_DATASET_ROOT

# Which label family each injector's faults should move.
SENSOR_OF_NODE = {'encoders': 'wheel', 'imu': 'imu', 'gps': 'gps'}

# fault_web polls parameters at 1 Hz and publishes /fault_state at 5 Hz, so a
# flip is quantized to roughly +/-1 s. Anything beyond this is a real defect,
# not quantization.
ONSET_TOLERANCE_SEC = 1.5
# Ignore this much data either side of onset when comparing before/after: the
# 4.0 s feature window straddles the transition and mixes the two regimes.
WINDOW_GUARD_SEC = 5.0
# Compare exactly one motion period either side of onset (figure8's omega has
# a 20 s period; straight's velocity cycle is also 20 s).
#
# Both halves of this were got wrong on the first pass and the numbers looked
# like a pipeline failure. An unmatched pre-window samples one phase of the
# motion while a long post-window averages over many, and the label swings
# ~2x within a single period -- so the comparison reported a large "drop" that
# was pure phase. And the run opens with a startup transient (the label peaks
# ~2x in the first 30 s, then decays for the rest of the run), so a pre-window
# anchored at t=0 measures the transient rather than the clean baseline.
# Adjacent, equal-length, whole-period windows control for both.
MOTION_PERIOD_SEC = 20.0


def _sensor_rows(df, label_col):
    """Rows of the sensor that actually carries `label_col`.

    The CSV is long-format (one row per tick per sensor) and a sensor's label
    columns are NaN on every other sensor's rows, so picking the sensor by its
    id ('odom0' vs 'wheel') is a guess. Picking it by where the label is
    populated is not.
    """
    if label_col not in df.columns:
        return None
    for sid, group in df.groupby('sensor_id'):
        if group[label_col].notna().any():
            return group
    return None


def gate_onset(df, scenario):
    """Gate 1 -- each applied fault shows up in /fault_state on time."""
    applied = scenario.get('applied_schedule', [])
    if not applied:
        return None, 'no fault applied (clean run)'

    details = []
    ok = True
    for entry in applied:
        for param in entry['params']:
            col = f'fault_{entry["node"]}_{param}__active'
            if col not in df.columns:
                ok = False
                details.append(f'{col}: MISSING from the CSV')
                continue
            flips = df.loc[df[col].astype(bool), 'stamp']
            if flips.empty:
                ok = False
                details.append(f'{param}: never went active')
                continue
            lag = float(flips.min()) - float(entry['t_applied_abs'])
            if not (-ONSET_TOLERANCE_SEC <= lag <= ONSET_TOLERANCE_SEC):
                ok = False
            details.append(f'{param}: +{lag:.2f}s')
    return ok, '; '.join(details)


def gate_response(df, scenario):
    """Gate 2 -- the label rises after onset."""
    applied = scenario.get('applied_schedule', [])
    if not applied:
        return None, 'clean run -- no rise expected'

    onset = min(float(a['t_applied_abs']) for a in applied)
    sensors = {SENSOR_OF_NODE[a['node']] for a in applied}
    details = []
    ok = True
    for sensor in sorted(sensors):
        col = f'label_R_win_{sensor}'
        rows = _sensor_rows(df, col)
        if rows is None:
            ok = False
            details.append(f'{sensor}: no rows carry {col}')
            continue
        lo, hi = onset - WINDOW_GUARD_SEC, onset + WINDOW_GUARD_SEC
        pre = rows.loc[(rows.stamp > lo - MOTION_PERIOD_SEC)
                       & (rows.stamp < lo), col]
        post = rows.loc[(rows.stamp > hi)
                        & (rows.stamp < hi + MOTION_PERIOD_SEC), col]
        if pre.notna().sum() < 5 or post.notna().sum() < 5:
            ok = False
            details.append(f'{sensor}: too few samples either side of onset')
            continue
        pre_med, post_med = np.nanmedian(pre), np.nanmedian(post)
        if not post_med > pre_med:
            ok = False
        details.append(f'{sensor}: {pre_med:.1f} -> {post_med:.1f} '
                       f'(x{post_med / pre_med:.2f})')
    return ok, '; '.join(details)


def gate_excluded(df, manifest):
    """Gate 4 -- raw covariances exported for analysis, never as features."""
    in_csv = [c for c in df.columns if c.startswith('excluded_raw_cov_')]
    if not in_csv:
        return False, 'no excluded_raw_cov_* columns in the CSV'
    leaked = [c for c in manifest.get('features', [])
              if c.startswith('excluded_raw_cov_')]
    if leaked:
        return False, f'{len(leaked)} leaked into manifest["features"]: {leaked}'
    return True, f'{len(in_csv)} present, none in features'


def gate_monotonic(family, per_level):
    """Gate 3 -- median log-label strictly increases with magnitude level.

    Compared ACROSS runs over each run's post-onset segment, not within a run.
    Every run in a family shares the same motion, duration and onset, so their
    post-onset segments are directly comparable; a within-run before/after
    ratio instead measures the run's own baseline drift, which is large here
    and unrelated to magnitude.

    Run on log_label_R_win_* rather than the raw ratio because the label is
    heavy-tailed; a median in log space is the quantity the model is actually
    trained against (RELIABILITY_MODEL_DESIGN.md 3.2).
    """
    levels = sorted(per_level)
    if len(levels) < 2:
        return None, f'{family}: only {len(levels)} level(s) present'

    medians = []
    for level in levels:
        df, sensor, onset = per_level[level]
        col = f'log_label_R_win_{sensor}'
        rows = _sensor_rows(df, col)
        if rows is None:
            return False, f'{family}: L{level} has no {col}'
        post = rows.loc[rows.stamp > onset + WINDOW_GUARD_SEC, col]
        medians.append(float(np.nanmedian(post)))

    increasing = all(b > a for a, b in zip(medians, medians[1:]))
    shown = ' -> '.join(f'L{l}:{m:.3f}' for l, m in zip(levels, medians))
    return increasing, shown


def check(dataset_root, bag_root, specs, ekf, variant):
    dataset_root = os.path.expanduser(dataset_root)
    bag_root = os.path.expanduser(bag_root)
    results = []
    by_family = {}

    for spec in specs:
        csv_path = os.path.join(
            dataset_root, f'{spec.run_id}__{ekf}__{variant}.csv')
        scenario_path = os.path.join(bag_root, spec.run_id, 'scenario.json')
        if not os.path.exists(csv_path) or not os.path.exists(scenario_path):
            results.append((spec.run_id, {'files': (False, 'CSV or '
                                                   'scenario.json missing')}))
            continue

        df = pd.read_csv(csv_path)
        with open(f'{csv_path}.manifest.json') as f:
            manifest = json.load(f)
        with open(scenario_path) as f:
            scenario = json.load(f)

        results.append((spec.run_id, {
            'onset': gate_onset(df, scenario),
            'response': gate_response(df, scenario),
            'excluded': gate_excluded(df, manifest),
        }))

        applied = scenario.get('applied_schedule')
        if applied:
            sensor = SENSOR_OF_NODE[applied[0]['node']]
            onset = min(float(a['t_applied_abs']) for a in applied)
            by_family.setdefault(spec.fault_family, {})[
                spec.fault_magnitude_level] = (df, sensor, onset)

    monotonic = {family: gate_monotonic(family, per_level)
                 for family, per_level in by_family.items()}
    return results, monotonic


def _render(results, monotonic):
    def mark(ok):
        return {True: 'PASS', False: 'FAIL', None: 'n/a '}[ok]

    failed = 0
    print('\n' + '=' * 78)
    print('T5 pilot gates')
    print('=' * 78)
    for run_id, gates in results:
        print(f'\n{run_id}')
        for name, outcome in gates.items():
            ok, detail = outcome
            if ok is False:
                failed += 1
            print(f'  [{mark(ok)}] {name:<9} {detail}')

    print('\n' + '-' * 78)
    print('Gate 3 -- magnitude monotonicity (the decisive one)')
    for family, (ok, detail) in sorted(monotonic.items()):
        if ok is False:
            failed += 1
        print(f'  [{mark(ok)}] {family:<16} {detail}')

    print('\n' + '=' * 78)
    if failed:
        print(f'{failed} gate(s) FAILED -- do not start T6')
    else:
        print('all gates passed -- T6 is clear to run')
        print('(gate 5, disjoint train/test run_ids, needs T7 and is not '
              'checked here)')
    print('=' * 78)
    return failed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix', default=None)
    p.add_argument('--bag-root', default=DEFAULT_BAG_ROOT)
    p.add_argument('--dataset-root', default=DEFAULT_DATASET_ROOT)
    p.add_argument('--ekf', default='ekf_local', choices=['ekf_local',
                                                          'ekf_global'])
    p.add_argument('--variant', default='int', choices=['int', 'noint'],
                   help='int = exported with EKF innovation features')
    p.add_argument('--family', action='append', default=None)
    p.add_argument('--motion', action='append', default=None)
    p.add_argument('--level', action='append', default=None)
    args = p.parse_args(argv)

    specs = select(load_matrix(args.matrix or default_matrix_path()),
                   families=args.family, motions=args.motion,
                   levels=args.level)
    if not specs:
        print('no runs matched the given filters', file=sys.stderr)
        return 1

    results, monotonic = check(args.dataset_root, args.bag_root, specs,
                               args.ekf, args.variant)
    return 1 if _render(results, monotonic) else 0


if __name__ == '__main__':
    sys.exit(main())
