#!/usr/bin/env python3
"""CLI: many per-run CSVs -> one split, standardized dataset (T7).

    ros2 run aiasf_dataset assemble_dataset \\
        --datasets ~/datasets --bags ~/bags \\
        --ekf ekf_local --variant int \\
        --out ~/datasets/assembled/ekf_local__int

The exporter writes one row per `(tick, sensor_id)`; the model needs every
sensor at once, so the first job here is the pivot to one row per tick
(RELIABILITY_MODEL_DESIGN.md §2.1). The rest is split discipline (§4.3),
presence bits (§2.4) and a train-only standardization (§2.5).

Four things that look like details and are not:

  * `xcheck_*` and `fault_*` are GLOBAL, already duplicated onto every
    sensor's row. They are de-duplicated, never suffixed per sensor — and the
    pivot is done by splitting on `sensor_id` rather than with `df.pivot`,
    because feature columns are already sensor-prefixed (`wheel_*`, `imu_*`)
    and pivoting would double-prefix them.
  * A missing sensor is zero-filled and flagged with a presence bit. It is
    never imputed: dropout is an injected fault type, so a plausible-looking
    value here is a lie the model would learn.
  * Feature column sets must be IDENTICAL across runs. A difference is a bug
    in the export, not data, so it fails loudly. Only `fault_*` may differ
    (it depends on which injectors `fault_web` saw online) and is unioned.
  * The two Decision-2 variants and the two `R_base` denominators must never
    be mixed in one dataset: one changes the input width, the other changes
    what the target means.
"""

import argparse
import glob
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import splits as splits_mod
from . import standardize as standardize_mod
from .csv_writer import classify_columns

# Mirrors export_run._SENSOR_NAME: the CSV's sensor_id -> the feature prefix
# that sensor's columns carry.
SENSOR_NAME = {'odom0': 'wheel', 'imu0': 'imu', 'odom1': 'gps'}
SENSOR_ORDER = ('wheel', 'imu', 'gps')

# Columns that are properties of the TICK, not of the sensor whose row they
# happen to sit on (§2.1).
GLOBAL_EXACT = ('stamp',)
GLOBAL_PREFIXES = ('xcheck_', 'fault_')

# <run_id>__<ekf>__<int|noint>.csv, as written by run_scenario.export_bag.
CSV_RE = re.compile(r'^(?P<run_id>.+)__(?P<ekf>ekf_[a-z]+)__(?P<variant>int|noint)\.csv$')

META_COLUMNS = ('run_id', 'split', 'motion_pattern', 'fault_family',
                'fault_magnitude_level', 'compound', 'seed', 'onset_stamp',
                't_rel')

LABEL_PREFIX = 'log_label_R_win_'
MASK_PREFIX = 'label_mask_'


@dataclass
class RunRef:
    run_id: str
    csv_path: str
    manifest: dict
    scenario: dict
    meta: dict = field(default_factory=dict)


# -- discovery -------------------------------------------------------------
def scenario_metadata(scenario, run_id):
    """The stratification keys the split needs, from the runner's contract."""
    missing = [k for k in ('run_id', 'motion_pattern', 'fault_family',
                           'fault_magnitude_level')
               if k not in scenario]
    if missing:
        raise RuntimeError(
            f'{run_id}: scenario.json is missing {missing} — it predates the '
            f'T3 contract (MVP_EXECUTION_PLAN.md §4.3) and cannot be split by '
            f'fault family or magnitude')

    # Detection latency (T10) is measured against the schedule the driver
    # ACTUALLY applied, not against the fault_* columns: fault_web polls at
    # 1 Hz and publishes at 5 Hz, so those flip ~±1 s late.
    applied = [stage.get('t_applied_abs')
               for stage in scenario.get('applied_schedule', [])
               if stage.get('ok') and stage.get('t_applied_abs') is not None]
    return {
        'run_id': scenario['run_id'],
        'motion_pattern': scenario['motion_pattern'],
        'fault_family': scenario['fault_family'],
        'fault_magnitude_level': int(scenario['fault_magnitude_level']),
        'compound': bool(scenario.get('compound', False)),
        'seed': scenario.get('seed'),
        'onset_stamp': float(min(applied)) if applied else float('nan'),
        'sim_t0': float(scenario.get('sim_t0', 0.0)),
        'duration_sec': scenario.get('duration_sec'),
    }


def discover_runs(dataset_root, bag_root, ekf='ekf_local', variant='int',
                  run_ids=None):
    """Exported CSVs of one (ekf, variant) + their manifest + scenario.json."""
    dataset_root = os.path.expanduser(dataset_root)
    bag_root = os.path.expanduser(bag_root)
    wanted = set(run_ids) if run_ids else None

    found = []
    for csv_path in sorted(glob.glob(os.path.join(dataset_root, '*.csv'))):
        match = CSV_RE.match(os.path.basename(csv_path))
        if not match:
            # e.g. a hand-exported run001.csv: no (ekf, variant) tag, so there
            # is no way to tell which column set it carries. Skip, don't guess.
            continue
        if match.group('ekf') != ekf or match.group('variant') != variant:
            continue
        run_id = match.group('run_id')
        if wanted is not None and run_id not in wanted:
            continue

        manifest_path = f'{csv_path}.manifest.json'
        if not os.path.exists(manifest_path):
            raise RuntimeError(f'{run_id}: no manifest beside {csv_path}')
        scenario_path = os.path.join(bag_root, run_id, 'scenario.json')
        if not os.path.exists(scenario_path):
            raise RuntimeError(
                f'{run_id}: no scenario.json at {scenario_path} — the split '
                f'holds out fault families and magnitudes, which only the '
                f'runner records (MVP_EXECUTION_PLAN.md §4.3)')

        with open(manifest_path) as f:
            manifest = json.load(f)
        with open(scenario_path) as f:
            scenario = json.load(f)
        ref = RunRef(run_id, csv_path, manifest, scenario)
        ref.meta = scenario_metadata(scenario, run_id)
        found.append(ref)

    if wanted is not None:
        absent = wanted - {r.run_id for r in found}
        if absent:
            raise RuntimeError(f'requested runs not exported as '
                               f'{ekf}/{variant}: {sorted(absent)}')
    return found


# -- the pivot -------------------------------------------------------------
def is_global_column(col):
    return col in GLOBAL_EXACT or col.startswith(GLOBAL_PREFIXES)


def pivot_run(df, sensor_names=None):
    """One row per (tick, sensor_id) -> one row per tick (§2.1).

    Returns (frame, info). `info['owner']` maps each per-sensor column to the
    sensor that populated it; `info['sensors']` is the sensors seen.
    """
    sensor_names = sensor_names or SENSOR_NAME
    for required in ('tick', 'sensor_id'):
        if required not in df.columns:
            raise ValueError(f'input frame has no {required!r} column')

    global_cols = [c for c in df.columns if is_global_column(c)]
    if global_cols:
        # Identical on every sensor's row for a given tick, so `first`
        # (which skips NaN) de-duplicates without choosing arbitrarily.
        merged = df.groupby('tick', as_index=False)[global_cols].first()
    else:
        merged = df[['tick']].drop_duplicates().reset_index(drop=True)

    owner, sensors, blocks = {}, [], {}
    for sensor_id, part in df.groupby('sensor_id', sort=True):
        name = sensor_names.get(sensor_id, sensor_id)
        if part['tick'].duplicated().any():
            raise ValueError(
                f'sensor {sensor_id} has duplicate ticks — the pivot would '
                f'silently multiply rows')
        keep = [c for c in part.columns
                if c not in ('tick', 'sensor_id') and not is_global_column(c)
                and part[c].notna().any()]
        for col in keep:
            if col in owner:
                raise ValueError(
                    f'column {col!r} is populated by both {owner[col]!r} and '
                    f'{name!r} — it is global and must be listed as such, or '
                    f'the export is double-writing it')
            owner[col] = name
        sub = part[['tick'] + keep].copy()
        sub[f'present_{name}'] = 1
        merged = merged.merge(sub, on='tick', how='outer')
        sensors.append(name)
        blocks[name] = keep

    for name in sensors:
        present = f'present_{name}'
        merged[present] = merged[present].fillna(0).astype(int)
        # Zero-fill the FEATURES of a sensor that emitted no row at this tick;
        # leave its labels NaN so the masked loss (T8) drops that head instead
        # of training it towards a fabricated zero.
        feature_block = classify_columns(blocks[name])['features']
        absent = merged[present] == 0
        if absent.any() and feature_block:
            merged.loc[absent, feature_block] = 0.0

    merged = merged.sort_values('tick').reset_index(drop=True)
    return merged, {'owner': owner, 'sensors': sensors, 'blocks': blocks}


# -- assembly --------------------------------------------------------------
def _run_config(ref):
    config = ref.manifest.get('run_config')
    if not config:
        raise RuntimeError(
            f'{ref.run_id}: manifest has no `run_config` block, so there is no '
            f'way to tell which Decision-2 variant or which R_base denominator '
            f'produced it. Re-export the bag.')
    if 'include_filter_internals' not in config:
        raise RuntimeError(
            f'{ref.run_id}: run_config has no `include_filter_internals`, so '
            f'the input width it was exported at is unknown. Re-export.')
    # `r_base_model` was added to the manifest by the same change that
    # introduced the conditioned model, so a manifest without the key was
    # necessarily exported against the per-category constants. Normalizing
    # rather than rejecting keeps the pre-R_base clean baselines usable; a
    # genuine mix of denominators still fails below.
    config = dict(config)
    config.setdefault('r_base_model', 'constant')
    return config


def assemble(runs, keep_analysis_columns=False):
    """Pivot every run, reconcile schemas, concatenate. Returns (df, info)."""
    if not runs:
        raise RuntimeError('no runs to assemble')

    frames, feature_ref, config_ref, filled = [], None, None, 0
    for ref in runs:
        raw = pd.read_csv(ref.csv_path)
        piv, _ = pivot_run(raw)
        groups = classify_columns(list(piv.columns))

        if feature_ref is None:
            feature_ref = list(groups['features'])
            config_ref = _run_config(ref)
        else:
            here, there = set(groups['features']), set(feature_ref)
            if here != there:
                raise RuntimeError(
                    f'{ref.run_id}: feature columns differ from '
                    f'{runs[0].run_id} — only in this run: '
                    f'{sorted(here - there)}; missing here: '
                    f'{sorted(there - here)}. A feature-schema difference is '
                    f'an export bug, not data.')
            config = _run_config(ref)
            for key, consequence in (
                    ('include_filter_internals', 'change the input width'),
                    ('r_base_model', 'combine two different targets')):
                if config.get(key) != config_ref.get(key):
                    raise RuntimeError(
                        f'{ref.run_id}: run_config[{key!r}] is '
                        f'{config.get(key)!r} but {runs[0].run_id} has '
                        f'{config_ref.get(key)!r}. Mixing them would '
                        f'{consequence}.')

        if not keep_analysis_columns:
            piv = piv.drop(columns=groups['diagnostic']
                           + groups['excluded_analysis_only'])

        # Features of a PRESENT sensor can still be NaN — xcheck_* is skipped
        # when its whole window is empty. Zero-fill and count, rather than
        # letting a NaN reach the first backward pass.
        present_features = [c for c in feature_ref if c in piv.columns]
        nan_count = int(piv[present_features].isna().to_numpy().sum())
        if nan_count:
            filled += nan_count
            piv[present_features] = piv[present_features].fillna(0.0)

        meta = ref.meta
        piv = pd.concat([
            pd.DataFrame({
                'run_id': ref.run_id,
                'motion_pattern': meta['motion_pattern'],
                'fault_family': meta['fault_family'],
                'fault_magnitude_level': meta['fault_magnitude_level'],
                'compound': meta['compound'],
                'seed': meta['seed'],
                'onset_stamp': meta['onset_stamp'],
                't_rel': piv['stamp'] - meta['sim_t0'],
            }, index=piv.index),
            piv,
        ], axis=1)
        frames.append(piv)

    # `fault_*` legitimately differs between runs (it depends on which
    # injectors fault_web saw online), so concat unions those and fills NaN.
    df = pd.concat(frames, ignore_index=True, sort=False)

    sensors = [s for s in SENSOR_ORDER if f'present_{s}' in feature_ref]
    feature_columns = ([c for c in feature_ref if not c.startswith('present_')]
                       + [f'present_{s}' for s in sensors])
    label_columns, mask_columns, masks = [], [], {}
    for sensor in sensors:
        label = f'{LABEL_PREFIX}{sensor}'
        if label not in df.columns:
            continue
        mask = f'{MASK_PREFIX}{sensor}'
        # The LOSS mask, deliberately a separate tensor from the §2.4 presence
        # mask: a sensor can be present in the features and still have an
        # unusable label (an empty residual window scores NaN).
        masks[mask] = np.isfinite(
            pd.to_numeric(df[label], errors='coerce')).astype(int)
        label_columns.append(label)
        mask_columns.append(mask)
    if masks:
        df = pd.concat([df, pd.DataFrame(masks, index=df.index)], axis=1)

    info = {
        'feature_columns': feature_columns,
        'label_columns': label_columns,
        'mask_columns': mask_columns,
        'sensors': sensors,
        'run_config': config_ref,
        'feature_nan_filled': filled,
    }
    return df, info


def order_columns(df, info):
    """meta, identifiers, features, labels, masks, then everything else."""
    groups = classify_columns(list(df.columns))
    lead = [c for c in META_COLUMNS if c in df.columns]
    lead += [c for c in groups['identifiers'] if c not in lead]
    lead += info['feature_columns']
    lead += [c for c in groups['labels'] if c not in lead]
    lead += info['mask_columns']
    rest = [c for c in df.columns if c not in lead]
    return df[lead + rest]


def write_split(df, path, fmt='csv'):
    if fmt == 'parquet':
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def assemble_dataset(dataset_root, bag_root, out_dir, ekf='ekf_local',
                     variant='int', heldout_cells=None, val_fraction=0.2,
                     seed=0, fmt='csv', keep_analysis_columns=False,
                     run_ids=None):
    runs = discover_runs(dataset_root, bag_root, ekf, variant, run_ids)
    if not runs:
        raise RuntimeError(
            f'no exported runs matched *__{ekf}__{variant}.csv under '
            f'{os.path.expanduser(dataset_root)}')

    df, info = assemble(runs, keep_analysis_columns=keep_analysis_columns)
    assignment = splits_mod.assign_splits(
        [r.meta for r in runs], heldout_cells=heldout_cells,
        val_fraction=val_fraction, seed=seed)

    of_run = {}
    for split in ('train', 'val', 'test'):
        for run_id in assignment[split]:
            of_run[run_id] = split
    df = df.assign(split=df['run_id'].map(of_run))
    df = order_columns(df, info)

    out_dir = os.path.expanduser(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # mu/sigma from the TRAIN rows only, then frozen (§2.5). Fitting on the
    # whole frame would leak the test runs' scale into training.
    train_rows = df[df['split'] == 'train']
    stats = standardize_mod.fit(train_rows, info['feature_columns'])
    standardize_mod.save(stats, os.path.join(out_dir, 'standardization.json'))
    splits_mod.save(assignment, os.path.join(out_dir, 'splits.json'))

    ext = 'parquet' if fmt == 'parquet' else 'csv'
    rows = {}
    for split in ('train', 'val', 'test'):
        part = df[df['split'] == split]
        rows[split] = int(len(part))
        write_split(part, os.path.join(out_dir, f'{split}.{ext}'), fmt)

    manifest = {
        'ekf_config': ekf,
        'variant': variant,
        'run_config': info['run_config'],
        'feature_columns': info['feature_columns'],
        'label_columns': info['label_columns'],
        'mask_columns': info['mask_columns'],
        'sensors': info['sensors'],
        'input_dim': len(info['feature_columns']),
        'standardization': 'standardization.json',
        'splits': 'splits.json',
        'split_runs': {k: assignment[k] for k in ('train', 'val', 'test')},
        'heldout_cells': assignment['heldout_cells'],
        'split_rows': rows,
        'n_runs': len(runs),
        'feature_nan_filled': info['feature_nan_filled'],
        'keep_analysis_columns': keep_analysis_columns,
        'format': ext,
        'source_runs': [r.meta for r in runs],
    }
    with open(os.path.join(out_dir, 'dataset_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', default='~/datasets',
                   help='directory of exported per-run CSVs')
    p.add_argument('--bags', default='~/bags',
                   help='bag root; each run_id has a scenario.json there')
    p.add_argument('--out', required=True, help='output directory')
    p.add_argument('--ekf', default='ekf_local', choices=('ekf_local', 'ekf_global'))
    p.add_argument('--variant', default='int', choices=('int', 'noint'),
                   help='int = with EKF innovation features (Decision 2)')
    p.add_argument('--heldout-cell', action='append', default=None,
                   metavar='FAMILY:LEVEL',
                   help='test-set cell, repeatable. Default: the highest '
                        'magnitude of every swept family, plus every '
                        'compound run.')
    p.add_argument('--val-fraction', type=float, default=0.2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--format', default='csv', choices=('csv', 'parquet'))
    p.add_argument('--keep-analysis-columns', action='store_true',
                   help='keep diag_* and excluded_raw_cov_* in the output '
                        '(never features either way)')
    p.add_argument('--run', action='append', default=None, dest='run_ids',
                   help='restrict to these run_ids, repeatable')
    args = p.parse_args()

    cells = ([splits_mod.parse_cell(c) for c in args.heldout_cell]
             if args.heldout_cell else None)
    manifest = assemble_dataset(
        args.datasets, args.bags, args.out, ekf=args.ekf, variant=args.variant,
        heldout_cells=cells, val_fraction=args.val_fraction, seed=args.seed,
        fmt=args.format, keep_analysis_columns=args.keep_analysis_columns,
        run_ids=args.run_ids)

    print(f"{manifest['n_runs']} runs -> {args.out}  "
          f"({manifest['ekf_config']}/{manifest['variant']}, "
          f"input_dim={manifest['input_dim']}, "
          f"heads={len(manifest['label_columns'])})")
    for split in ('train', 'val', 'test'):
        runs = manifest['split_runs'][split]
        print(f"  {split:<5} {len(runs):>3} runs  "
              f"{manifest['split_rows'][split]:>7} rows")
    print(f"  held-out cells: {manifest['heldout_cells'] or 'none'}")
    if manifest['feature_nan_filled']:
        print(f"  zero-filled {manifest['feature_nan_filled']} NaN feature "
              f"cells (present sensors with an empty cross-check window)")


if __name__ == '__main__':
    main()
