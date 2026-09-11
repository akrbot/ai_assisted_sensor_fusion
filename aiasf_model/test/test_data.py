"""Loading T7's assembled output — RELIABILITY_MODEL_DESIGN.md §2.3, §2.5.

The fixture deliberately reproduces the shape of a real split CSV: the features
named by the manifest sit among meta columns, identifiers, `fault_*` columns and
the labels themselves. The real files carry 287 columns for 64 features, so a
loader that selects positionally would silently train on the cheat.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from aiasf_model.config import DatasetContract
from aiasf_model.data import apply_standardization, load_split

FEATURES = ['wheel_vx_mean', 'wheel_vx_var', 'imu_vyaw_mean',
            'xcheck_odom_yawrate_minus_gyro_z_mean',
            'present_wheel', 'present_imu']
LABELS = ['log_label_R_win_wheel', 'log_label_R_win_imu']
MASKS = ['label_mask_wheel', 'label_mask_imu']


def write_dataset(tmp_path, n=12, nan_row=None):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        'run_id': ['clean__L0__straight__s1'] * n,
        'split': ['train'] * n,
        'motion_pattern': ['straight'] * n,
        'fault_family': ['clean'] * n,
        'fault_magnitude_level': [0] * n,
        'compound': [False] * n,
        'seed': [1] * n,
        'onset_stamp': [np.nan] * n,
        't_rel': np.arange(n) * 0.2,
        'tick': np.arange(n),
        'stamp': 1e9 + np.arange(n),
        'sensor_id': ['odom0'] * n,
        'wheel_vx_mean': rng.normal(size=n),
        'wheel_vx_var': rng.normal(size=n),
        'imu_vyaw_mean': rng.normal(size=n),
        'xcheck_odom_yawrate_minus_gyro_z_mean': rng.normal(size=n),
        'present_wheel': np.ones(n),
        'present_imu': np.ones(n),
        'log_label_R_win_wheel': rng.normal(size=n),
        'log_label_R_win_imu': rng.normal(size=n),
        # Columns §2.3 forbids as inputs; present in the file on purpose.
        'excluded_raw_cov_wheel_vx': rng.normal(size=n),
        'diag_var_wheel_vx': rng.normal(size=n),
        'fault_wheel_bias': rng.normal(size=n),
        'w_label_wheel': rng.normal(size=n),
    })
    frame['label_mask_wheel'] = 1
    frame['label_mask_imu'] = 1
    if nan_row is not None:
        # A dropout longer than the 4.0 s window: no label, mask cleared.
        frame.loc[nan_row, 'log_label_R_win_imu'] = np.nan
        frame.loc[nan_row, 'label_mask_imu'] = 0

    for split in ('train', 'val', 'test'):
        frame.to_csv(tmp_path / f'{split}.csv', index=False)

    manifest = {
        'feature_columns': FEATURES, 'label_columns': LABELS,
        'mask_columns': MASKS, 'sensors': ['wheel', 'imu'],
        'input_dim': len(FEATURES), 'ekf_config': 'ekf_local', 'variant': 'int',
        'run_config': {'include_filter_internals': True},
    }
    (tmp_path / 'dataset_manifest.json').write_text(json.dumps(manifest))

    fitted = [c for c in FEATURES if not c.startswith('present_')]
    stats = {
        'mean': {c: float(frame[c].mean()) for c in fitted},
        'std': {c: float(frame[c].std(ddof=0)) for c in fitted},
        'passthrough': ['present_wheel', 'present_imu'],
    }
    (tmp_path / 'standardization.json').write_text(json.dumps(stats))
    return frame, stats


def test_only_manifest_features_are_loaded(tmp_path):
    """§2.3's forbidden columns are in the file but must never reach x."""
    write_dataset(tmp_path)
    split = load_split(str(tmp_path), 'train')
    assert split.x.shape == (12, len(FEATURES))
    assert split.contract.feature_columns == FEATURES


def test_contract_rejects_a_leaking_feature_list():
    """The guard is on the contract itself, so a bad manifest fails loudly."""
    for leak in ('excluded_raw_cov_wheel_vx', 'diag_var_wheel_vx',
                 'fault_wheel_bias', 'w_label_wheel', 'stamp', 'sensor_id'):
        with pytest.raises(ValueError, match='forbids'):
            DatasetContract({
                'feature_columns': FEATURES + [leak], 'label_columns': LABELS,
                'mask_columns': MASKS, 'sensors': ['wheel', 'imu'],
                'input_dim': len(FEATURES) + 1,
            })


def test_contract_rejects_width_disagreeing_with_column_list():
    with pytest.raises(ValueError, match='input_dim'):
        DatasetContract({
            'feature_columns': FEATURES, 'label_columns': LABELS,
            'mask_columns': MASKS, 'sensors': ['wheel', 'imu'],
            'input_dim': 99,
        })


def test_standardization_matches_hand_computed_z_score(tmp_path):
    frame, stats = write_dataset(tmp_path)
    split = load_split(str(tmp_path), 'train')
    col = 'wheel_vx_mean'
    expected = (frame[col].to_numpy() - stats['mean'][col]) / stats['std'][col]
    got = split.x[:, FEATURES.index(col)].numpy()
    assert np.allclose(got, expected, atol=1e-6)


def test_presence_bits_pass_through_untransformed(tmp_path):
    """§2.4: z-scoring a presence bit would turn "this sensor was missing"
    into a value that depends on how often it was missing in training."""
    write_dataset(tmp_path)
    split = load_split(str(tmp_path), 'train')
    for col in ('present_wheel', 'present_imu'):
        assert np.allclose(split.x[:, FEATURES.index(col)].numpy(), 1.0)


def test_nan_label_is_zeroed_and_masked(tmp_path):
    """The autograd trap: a NaN label must not reach the tensor at all."""
    write_dataset(tmp_path, nan_row=3)
    split = load_split(str(tmp_path), 'train')
    assert torch.isfinite(split.y).all(), 'NaN label reached the target tensor'
    assert split.mask[3, 1].item() == 0.0
    assert split.mask[3, 0].item() == 1.0
    assert split.label_coverage()[1] < 1.0


def test_mask_is_cleared_even_if_the_assembler_left_it_set(tmp_path):
    """Defensive: a NaN label with a stale mask of 1 would train on garbage."""
    frame, _ = write_dataset(tmp_path)
    frame.loc[2, 'log_label_R_win_wheel'] = np.nan   # mask deliberately left 1
    frame.to_csv(tmp_path / 'train.csv', index=False)
    split = load_split(str(tmp_path), 'train')
    assert split.mask[2, 0].item() == 0.0
    assert torch.isfinite(split.y).all()


def test_non_finite_feature_is_rejected(tmp_path):
    """The assembler zero-fills absent sensors, so a NaN feature is a bug."""
    frame, _ = write_dataset(tmp_path)
    frame.loc[1, 'wheel_vx_mean'] = np.nan
    frame.to_csv(tmp_path / 'train.csv', index=False)
    with pytest.raises(ValueError, match='non-finite'):
        load_split(str(tmp_path), 'train')


def test_apply_standardization_rejects_a_missing_column():
    frame = pd.DataFrame({'a': [1.0, 2.0]})
    stats = {'mean': {'b': 0.0}, 'std': {'b': 1.0}, 'passthrough': []}
    with pytest.raises(KeyError, match='out of sync'):
        apply_standardization(frame, stats)


def test_meta_columns_survive_for_downstream_stratification(tmp_path):
    """T10 measures detection latency against `onset_stamp` per run."""
    write_dataset(tmp_path)
    split = load_split(str(tmp_path), 'train')
    for col in ('run_id', 'fault_family', 'fault_magnitude_level', 't_rel'):
        assert col in split.meta.columns
