#!/usr/bin/env python3
"""Run a whole matrix: expand the YAML, execute every row, log, summarize.

Resumable by construction -- a row whose bag already carries a metadata.yaml is
skipped -- because the full matrix is ~3 h of sim and losing it to a crash on
row 50 is not acceptable. The run log is JSON Lines, appended after every row,
so `tail -f` on it is a live progress view and it survives a kill -9.

  # T5 pilot: figure8 x {wheel bias, imu gyro_z bias} x 3 magnitudes
  ros2 run aiasf_scenarios run_matrix --matrix .../matrix_mvp.yaml \
      --family wheel_bias --family imu_gyro_bias --motion figure8

  # T6 full matrix, then the held-out compound set
  ros2 run aiasf_scenarios run_matrix --matrix .../matrix_mvp.yaml
  ros2 run aiasf_scenarios run_matrix --matrix .../matrix_compound_heldout.yaml
"""

import argparse
import json
import os
import sys
import time

from ament_index_python.packages import get_package_share_directory

from .matrix import load_matrix, select
from .run_scenario import (DEFAULT_BAG_ROOT, DEFAULT_DATASET_ROOT, run_one)


def default_matrix_path(name='matrix_mvp.yaml'):
    return os.path.join(
        get_package_share_directory('aiasf_scenarios'), 'config', name)


def _append_log(path, record):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'a') as f:
        f.write(json.dumps(record) + '\n')


def _summarize(results, started):
    ok = [r for r in results if r['ok'] and not r['skipped']]
    skipped = [r for r in results if r['skipped']]
    failed = [r for r in results if not r['ok']]

    print('\n' + '=' * 70)
    print(f'matrix complete in {(time.monotonic() - started) / 60:.1f} min: '
          f'{len(ok)} recorded, {len(skipped)} skipped, {len(failed)} failed')
    for r in failed:
        print(f'  FAILED  {r["run_id"]}: {r["reason"]}')
    print('=' * 70)
    return failed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix', default=None,
                   help='matrix YAML (default: the installed matrix_mvp.yaml)')
    p.add_argument('--bag-root', default=DEFAULT_BAG_ROOT)
    p.add_argument('--dataset-root', default=DEFAULT_DATASET_ROOT)
    p.add_argument('--run-log', default=None,
                   help='JSON Lines run log (default: <bag-root>/run_log.jsonl)')
    p.add_argument('--family', action='append', default=None,
                   help='only these fault families (repeatable)')
    p.add_argument('--motion', action='append', default=None,
                   help='only these motion patterns (repeatable)')
    p.add_argument('--level', action='append', default=None,
                   help='only these magnitude levels (repeatable)')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--dry-run', action='store_true',
                   help='list the runs that would execute, then exit')
    p.add_argument('--export', action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument('--skip-existing', action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument('--force-kill-gazebo', action=argparse.BooleanOptionalAction,
                   default=True)
    p.add_argument('--stop-on-failure', action='store_true',
                   help='abort the matrix on the first failed run')
    args = p.parse_args(argv)

    matrix_path = args.matrix or default_matrix_path()
    specs = select(load_matrix(matrix_path), families=args.family,
                   motions=args.motion, levels=args.level, limit=args.limit)

    if not specs:
        print('no runs matched the given filters', file=sys.stderr)
        return 1

    total_sim = sum(s.duration_sec for s in specs)
    print(f'{matrix_path}: {len(specs)} run(s), {total_sim / 60:.0f} min of sim '
          f'(plus ~1 min relaunch overhead each)')
    if args.dry_run:
        for s in specs:
            print(f'  {s.run_id:<52} {s.fault_family:<18} '
                  f'L{s.fault_magnitude_level} {s.motion_pattern:<8} '
                  f'seed={s.seed} {s.fault_params}')
        return 0

    run_log = args.run_log or os.path.join(
        os.path.expanduser(args.bag_root), 'run_log.jsonl')
    started = time.monotonic()
    results = []

    for i, spec in enumerate(specs, start=1):
        print(f'\n--- [{i}/{len(specs)}] {spec.run_id} ---')
        try:
            result = run_one(
                spec, bag_root=args.bag_root, dataset_root=args.dataset_root,
                do_export=args.export, skip_existing=args.skip_existing,
                force_kill_gazebo=args.force_kill_gazebo)
        except KeyboardInterrupt:
            print('\ninterrupted -- the matrix is resumable, rerun to continue')
            _summarize(results, started)
            return 130

        result['matrix'] = matrix_path
        result['index'] = i
        result['utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        results.append(result)
        _append_log(run_log, result)

        if not result['ok'] and args.stop_on_failure:
            print(f'stopping: {spec.run_id} failed ({result["reason"]})')
            break

    return 1 if _summarize(results, started) else 0


if __name__ == '__main__':
    sys.exit(main())
