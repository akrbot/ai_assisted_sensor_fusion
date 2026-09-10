"""T7 assembler: the pivot, the presence bits, schema reconciliation and the
end-to-end leakage check (pilot gate 5).

Fixtures are built in the exporter's own shape — one row per
(tick, sensor_id), sensor-prefixed features, global `xcheck_*`/`fault_*`
duplicated onto every row — and the manifest is written by the exporter's own
`write_run_csv`, so a change to the column-group rules breaks these tests
rather than silently changing what counts as a feature.
"""

import json
import os

from aiasf_dataset import assemble, splits, standardize
from aiasf_dataset.csv_writer import write_run_csv

import numpy as np

import pandas as pd

import pytest


def _wheel_row(tick, value=1.0, label=2.0):
    return {
        'tick': tick, 'stamp': 0.02 * tick, 'sensor_id': 'odom0',
        'wheel_vx_mean': value, 'wheel_vx_gap_flag': 0.0,
        'wheel_vx_nu_mean': 0.1 * value,
        'excluded_raw_cov_wheel_vx': 1e-3,
        'diag_var_wheel_vx': 0.5,
        'label_R_win_wheel_vx': label, 'w_label_wheel_vx': 0.5,
        'label_R_win_wheel': label, 'w_label_wheel': 0.5,
        'log_label_R_win_wheel': float(np.log(label)),
        'xcheck_odom_yawrate_minus_gyro_z_mean': 0.01 * tick,
        'xcheck_odom_yawrate_minus_gyro_z_var': 1e-4,
        'fault_encoders_rear_left.bias': 0.05,
        'fault_encoders_rear_left.bias__active': tick > 5,
    }


def _imu_row(tick, value=3.0, label=4.0):
    return {
        'tick': tick, 'stamp': 0.02 * tick, 'sensor_id': 'imu0',
        'imu_vyaw_mean': value, 'imu_vyaw_gap_flag': 0.0,
        'imu_vyaw_nu_mean': 0.1 * value,
        'excluded_raw_cov_imu_vyaw': 1e-3,
        'diag_var_imu_vyaw': 0.25,
        'label_R_win_imu_vyaw': label, 'w_label_imu_vyaw': 0.5,
        'label_R_win_imu': label, 'w_label_imu': 0.5,
        'log_label_R_win_imu': float(np.log(label)),
        'xcheck_odom_yawrate_minus_gyro_z_mean': 0.01 * tick,
        'xcheck_odom_yawrate_minus_gyro_z_var': 1e-4,
        'fault_encoders_rear_left.bias': 0.05,
        'fault_encoders_rear_left.bias__active': tick > 5,
    }


def _run_frame(ticks, imu_ticks=None, scale=1.0):
    imu_ticks = ticks if imu_ticks is None else imu_ticks
    rows = [_wheel_row(t, value=scale * (1.0 + t)) for t in ticks]
    rows += [_imu_row(t, value=scale * (3.0 + t)) for t in imu_ticks]
    return pd.DataFrame(rows)


def _write_run(dataset_dir, bag_dir, run_id, family, level, motion,
               df=None, ticks=(0, 1, 2, 3), ekf='ekf_local', variant='int',
               run_config=None, compound=False, seed=1):
    frame = _run_frame(list(ticks)) if df is None else df
    csv_path = os.path.join(dataset_dir, f'{run_id}__{ekf}__{variant}.csv')
    write_run_csv(frame, csv_path,
                  run_config=run_config or {'include_filter_internals': True,
                                            'r_base_model': 'affine_yawrate_sq'})
    os.makedirs(os.path.join(bag_dir, run_id), exist_ok=True)
    with open(os.path.join(bag_dir, run_id, 'scenario.json'), 'w') as f:
        json.dump({
            'run_id': run_id, 'motion_pattern': motion,
            'fault_family': family, 'fault_magnitude_level': level,
            'compound': compound, 'seed': seed, 'sim_t0': 0.0,
            'duration_sec': 150.0,
            'applied_schedule': ([] if family == 'clean' else [
                {'ok': True, 't_scheduled': 40.0, 't_applied': 40.0,
                 't_applied_abs': 43.3}]),
        }, f)
    return csv_path


@pytest.fixture
def matrix_dirs(tmp_path):
    dataset_dir = tmp_path / 'datasets'
    bag_dir = tmp_path / 'bags'
    dataset_dir.mkdir()
    bag_dir.mkdir()
    for level in (0, 1):
        for motion in ('straight', 'figure8'):
            _write_run(str(dataset_dir), str(bag_dir),
                       f'clean__L{level}__{motion}', 'clean', level, motion)
    for family in ('wheel_bias', 'imu_gyro_bias'):
        for level in (1, 2, 3):
            for motion in ('straight', 'figure8'):
                _write_run(str(dataset_dir), str(bag_dir),
                           f'{family}__L{level}__{motion}', family, level,
                           motion, df=_run_frame([0, 1, 2, 3], scale=level))
    return str(dataset_dir), str(bag_dir)


# -- the pivot -------------------------------------------------------------
def test_pivot_gives_one_row_per_tick_with_both_sensors_populated():
    piv, info = assemble.pivot_run(_run_frame([0, 1, 2, 3]))
    assert len(piv) == 4
    assert list(piv['tick']) == [0, 1, 2, 3]
    assert piv['wheel_vx_mean'].notna().all()
    assert piv['imu_vyaw_mean'].notna().all()
    assert info['sensors'] == ['imu', 'wheel']
    assert 'sensor_id' not in piv.columns


def test_global_columns_are_de_duplicated_not_suffixed():
    """xcheck_* and fault_* sit on BOTH sensors' rows already; a naive merge
    would emit xcheck_..._x / _y and double the fault schedule."""
    piv, _ = assemble.pivot_run(_run_frame([0, 1, 2]))
    assert 'xcheck_odom_yawrate_minus_gyro_z_mean' in piv.columns
    assert not [c for c in piv.columns if c.endswith(('_x', '_y'))]
    assert list(piv['xcheck_odom_yawrate_minus_gyro_z_mean']) == [0.0, 0.01, 0.02]
    assert list(piv['fault_encoders_rear_left.bias']) == [0.05, 0.05, 0.05]


def test_features_are_not_double_prefixed():
    piv, _ = assemble.pivot_run(_run_frame([0, 1]))
    assert 'wheel_wheel_vx_mean' not in piv.columns
    assert 'odom0_wheel_vx_mean' not in piv.columns


def test_missing_sensor_gets_a_zero_presence_bit_and_zero_features():
    # The IMU drops out for the last two ticks — a dropout longer than the
    # 4.0 s window means no row at all for that sensor (§2.4).
    piv, _ = assemble.pivot_run(_run_frame([0, 1, 2, 3], imu_ticks=[0, 1]))
    assert list(piv['present_imu']) == [1, 1, 0, 0]
    assert list(piv['present_wheel']) == [1, 1, 1, 1]
    assert list(piv['imu_vyaw_mean'][2:]) == [0.0, 0.0]
    assert piv['imu_vyaw_nu_mean'][2:].eq(0.0).all()


def test_a_missing_sensors_label_stays_nan_and_is_never_zero_filled():
    """Zero is a valid label value ('nominal'), so filling it would train the
    head towards a fabricated target instead of masking it out."""
    piv, _ = assemble.pivot_run(_run_frame([0, 1, 2, 3], imu_ticks=[0, 1]))
    assert piv['log_label_R_win_imu'][2:].isna().all()
    assert piv['log_label_R_win_wheel'].notna().all()


def test_duplicate_ticks_within_a_sensor_are_rejected():
    df = pd.concat([_run_frame([0, 1]), pd.DataFrame([_wheel_row(1)])],
                   ignore_index=True)
    with pytest.raises(ValueError, match='duplicate ticks'):
        assemble.pivot_run(df)


def test_a_column_written_by_two_sensors_is_rejected():
    df = _run_frame([0, 1])
    df.loc[df['sensor_id'] == 'imu0', 'wheel_vx_mean'] = 9.9
    with pytest.raises(ValueError, match='populated by both'):
        assemble.pivot_run(df)


# -- reconciliation --------------------------------------------------------
def test_a_feature_schema_difference_across_runs_fails_loudly(tmp_path):
    dataset_dir, bag_dir = tmp_path / 'd', tmp_path / 'b'
    dataset_dir.mkdir()
    bag_dir.mkdir()
    _write_run(str(dataset_dir), str(bag_dir), 'a__L1__straight',
               'wheel_bias', 1, 'straight')
    odd = _run_frame([0, 1, 2, 3])
    odd.loc[odd['sensor_id'] == 'odom0', 'wheel_vx_surprise'] = 1.0
    _write_run(str(dataset_dir), str(bag_dir), 'b__L1__straight',
               'wheel_bias', 1, 'straight', df=odd)
    runs = assemble.discover_runs(str(dataset_dir), str(bag_dir))
    with pytest.raises(RuntimeError, match='feature columns differ'):
        assemble.assemble(runs)


def test_mixing_the_two_decision_2_variants_is_rejected(tmp_path):
    dataset_dir, bag_dir = tmp_path / 'd', tmp_path / 'b'
    dataset_dir.mkdir()
    bag_dir.mkdir()
    _write_run(str(dataset_dir), str(bag_dir), 'a__L1__straight',
               'wheel_bias', 1, 'straight')
    _write_run(str(dataset_dir), str(bag_dir), 'b__L1__straight',
               'wheel_bias', 1, 'straight',
               run_config={'include_filter_internals': False,
                           'r_base_model': 'affine_yawrate_sq'})
    runs = assemble.discover_runs(str(dataset_dir), str(bag_dir))
    with pytest.raises(RuntimeError, match='include_filter_internals'):
        assemble.assemble(runs)


def test_mixing_two_r_base_denominators_is_rejected(tmp_path):
    dataset_dir, bag_dir = tmp_path / 'd', tmp_path / 'b'
    dataset_dir.mkdir()
    bag_dir.mkdir()
    _write_run(str(dataset_dir), str(bag_dir), 'a__L1__straight',
               'wheel_bias', 1, 'straight')
    _write_run(str(dataset_dir), str(bag_dir), 'b__L1__straight',
               'wheel_bias', 1, 'straight',
               run_config={'include_filter_internals': True,
                           'r_base_model': 'constant'})
    runs = assemble.discover_runs(str(dataset_dir), str(bag_dir))
    with pytest.raises(RuntimeError, match='r_base_model'):
        assemble.assemble(runs)


def test_a_run_without_scenario_json_is_refused(tmp_path):
    dataset_dir, bag_dir = tmp_path / 'd', tmp_path / 'b'
    dataset_dir.mkdir()
    bag_dir.mkdir()
    _write_run(str(dataset_dir), str(bag_dir), 'a__L1__straight',
               'wheel_bias', 1, 'straight')
    os.remove(os.path.join(str(bag_dir), 'a__L1__straight', 'scenario.json'))
    with pytest.raises(RuntimeError, match='scenario.json'):
        assemble.discover_runs(str(dataset_dir), str(bag_dir))


def test_discovery_selects_one_ekf_variant_pair(matrix_dirs):
    dataset_dir, bag_dir = matrix_dirs
    _write_run(dataset_dir, bag_dir, 'clean__L0__straight', 'clean', 0,
               'straight', variant='noint')
    assert len(assemble.discover_runs(dataset_dir, bag_dir, 'ekf_local', 'int')) == 16
    assert len(assemble.discover_runs(dataset_dir, bag_dir, 'ekf_local', 'noint')) == 1


# -- end to end ------------------------------------------------------------
def test_assemble_dataset_end_to_end(matrix_dirs, tmp_path):
    dataset_dir, bag_dir = matrix_dirs
    out = tmp_path / 'assembled'
    manifest = assemble.assemble_dataset(dataset_dir, bag_dir, str(out))

    assert manifest['n_runs'] == 16
    assert manifest['sensors'] == ['wheel', 'imu']
    assert manifest['label_columns'] == ['log_label_R_win_wheel',
                                         'log_label_R_win_imu']
    assert manifest['input_dim'] == len(manifest['feature_columns'])
    for name in ('train.csv', 'val.csv', 'test.csv', 'splits.json',
                 'standardization.json', 'dataset_manifest.json'):
        assert (out / name).exists()


def test_train_and_test_run_ids_are_disjoint_on_disk(matrix_dirs, tmp_path):
    """Pilot gate 5, on the real output rather than on the assignment dict."""
    dataset_dir, bag_dir = matrix_dirs
    out = tmp_path / 'assembled'
    assemble.assemble_dataset(dataset_dir, bag_dir, str(out))
    train = pd.read_csv(out / 'train.csv')
    val = pd.read_csv(out / 'val.csv')
    test = pd.read_csv(out / 'test.csv')
    assert set(train['run_id']) & set(test['run_id']) == set()
    assert set(train['run_id']) & set(val['run_id']) == set()
    assert set(val['run_id']) & set(test['run_id']) == set()
    assert len(test) > 0


def test_heldout_magnitudes_never_appear_in_training(matrix_dirs, tmp_path):
    dataset_dir, bag_dir = matrix_dirs
    out = tmp_path / 'assembled'
    manifest = assemble.assemble_dataset(dataset_dir, bag_dir, str(out))
    train = pd.read_csv(out / 'train.csv')
    for family, level in manifest['heldout_cells']:
        cell = train[(train['fault_family'] == family)
                     & (train['fault_magnitude_level'] == level)]
        assert cell.empty


def test_the_cheat_columns_are_never_features(matrix_dirs, tmp_path):
    """§2.3: the injector's own covariance, the fault schedule and the labels
    are all excluded by construction, not by the trainer remembering to."""
    dataset_dir, bag_dir = matrix_dirs
    out = tmp_path / 'assembled'
    manifest = assemble.assemble_dataset(dataset_dir, bag_dir, str(out))
    for col in manifest['feature_columns']:
        assert not col.startswith(('excluded_raw_cov_', 'diag_', 'fault_',
                                   'label_', 'w_label_', 'log_label_'))
        assert col not in ('tick', 'stamp', 'sensor_id', 'run_id')
    assert 'present_wheel' in manifest['feature_columns']
    assert 'present_imu' in manifest['feature_columns']


def test_analysis_columns_are_dropped_by_default_and_kept_on_request(
        matrix_dirs, tmp_path):
    dataset_dir, bag_dir = matrix_dirs
    assemble.assemble_dataset(dataset_dir, bag_dir, str(tmp_path / 'lean'))
    lean = pd.read_csv(tmp_path / 'lean' / 'train.csv')
    assert 'excluded_raw_cov_wheel_vx' not in lean.columns
    assert 'diag_var_wheel_vx' not in lean.columns
    assemble.assemble_dataset(dataset_dir, bag_dir, str(tmp_path / 'full'),
                              keep_analysis_columns=True)
    full = pd.read_csv(tmp_path / 'full' / 'train.csv')
    assert 'excluded_raw_cov_wheel_vx' in full.columns


def test_standardization_is_fitted_on_the_train_split_only(matrix_dirs, tmp_path):
    dataset_dir, bag_dir = matrix_dirs
    out = tmp_path / 'assembled'
    manifest = assemble.assemble_dataset(dataset_dir, bag_dir, str(out))
    stats = standardize.load(out / 'standardization.json')
    train = pd.read_csv(out / 'train.csv')
    refit = standardize.fit(train, manifest['feature_columns'])
    for col, mu in stats['mean'].items():
        assert mu == pytest.approx(refit['mean'][col])
    # ... and it is genuinely different from a fit over everything, which is
    # the leak this rules out.
    everything = pd.concat([train, pd.read_csv(out / 'test.csv')],
                           ignore_index=True)
    pooled = standardize.fit(everything, manifest['feature_columns'])
    assert any(stats['mean'][c] != pytest.approx(pooled['mean'][c])
               for c in stats['mean'])


def test_the_persisted_column_lists_round_trip_into_a_usable_matrix(
        matrix_dirs, tmp_path):
    """T8 derives its input width from this file, never from a constant."""
    dataset_dir, bag_dir = matrix_dirs
    out = tmp_path / 'assembled'
    manifest = assemble.assemble_dataset(dataset_dir, bag_dir, str(out))
    stats = standardize.load(out / 'standardization.json')
    train = standardize.apply(pd.read_csv(out / 'train.csv'), stats)
    x = train[manifest['feature_columns']].to_numpy(dtype=float)
    y = train[manifest['label_columns']].to_numpy(dtype=float)
    mask = train[manifest['mask_columns']].to_numpy(dtype=float)
    assert x.shape[1] == manifest['input_dim']
    assert np.isfinite(x).all()
    assert y.shape[1] == mask.shape[1] == len(manifest['label_columns'])
    # Every masked-in label is finite; that is exactly what the mask promises.
    assert np.isfinite(y[mask == 1]).all()


def test_splits_json_is_auditable(matrix_dirs, tmp_path):
    dataset_dir, bag_dir = matrix_dirs
    out = tmp_path / 'assembled'
    assemble.assemble_dataset(dataset_dir, bag_dir, str(out))
    assignment = splits.load(out / 'splits.json')
    assert splits.check_disjoint(assignment)
    assert assignment['seed'] == 0
    assert sorted(assignment['heldout_cells']) == [['imu_gyro_bias', 3],
                                                   ['wheel_bias', 3]]
