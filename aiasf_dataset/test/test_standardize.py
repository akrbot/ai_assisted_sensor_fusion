"""The two standardization rules that silently corrupt training if broken:
fit on train rows only, and never divide by a zero spread."""

import numpy as np

from aiasf_dataset import standardize

import pandas as pd

import pytest


FEATURES = ['wheel_vx_mean', 'wheel_vx_gap_flag', 'present_wheel']


def _frame(vx, split):
    return pd.DataFrame({
        'split': split,
        'wheel_vx_mean': vx,
        'wheel_vx_gap_flag': [0.0] * len(vx),
        'present_wheel': [1] * len(vx),
    })


def test_fit_uses_only_the_rows_it_is_given():
    df = pd.concat([_frame([0.0, 1.0, 2.0], 'train'),
                    _frame([100.0, 200.0], 'test')], ignore_index=True)
    stats = standardize.fit(df[df['split'] == 'train'], FEATURES)
    assert stats['mean']['wheel_vx_mean'] == pytest.approx(1.0)
    assert stats['std']['wheel_vx_mean'] == pytest.approx(np.std([0.0, 1.0, 2.0]))


def test_constant_feature_gets_unit_scale_not_a_division_by_zero():
    stats = standardize.fit(_frame([1.0, 2.0, 3.0], 'train'), FEATURES)
    assert stats['std']['wheel_vx_gap_flag'] == 1.0
    out = standardize.apply(_frame([1.0, 2.0, 3.0], 'train'), stats)
    assert np.all(np.isfinite(out['wheel_vx_gap_flag']))


def test_presence_bits_pass_through_untransformed():
    stats = standardize.fit(_frame([1.0, 2.0, 3.0], 'train'), FEATURES)
    assert 'present_wheel' not in stats['mean']
    assert stats['passthrough'] == ['present_wheel']
    out = standardize.apply(_frame([1.0, 2.0, 3.0], 'train'), stats)
    assert list(out['present_wheel']) == [1, 1, 1]


def test_apply_centres_the_train_split():
    train = _frame([0.0, 1.0, 2.0], 'train')
    stats = standardize.fit(train, FEATURES)
    out = standardize.apply(train, stats)
    assert out['wheel_vx_mean'].mean() == pytest.approx(0.0, abs=1e-12)
    assert out['wheel_vx_mean'].std(ddof=0) == pytest.approx(1.0)


def test_apply_rejects_a_frame_missing_a_fitted_column():
    stats = standardize.fit(_frame([1.0, 2.0], 'train'), FEATURES)
    with pytest.raises(KeyError):
        standardize.apply(pd.DataFrame({'present_wheel': [1]}), stats)
