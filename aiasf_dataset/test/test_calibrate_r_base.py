"""The R_base aggregation rule is forced by how the pooled label is computed,
so it is worth pinning: a clean run must score exactly 1.0 under the values
this tool emits."""

import os

from aiasf_dataset.calibrate_r_base import calibrate, component_catalog

from ament_index_python.packages import get_package_share_directory

import numpy as np

import pytest


def _ekf_config(name):
    return os.path.join(
        get_package_share_directory('kalmanfilters'), 'config', f'{name}.yaml')


def test_catalog_matches_the_local_ekf_fusion_mask():
    catalog = component_catalog(_ekf_config('ekf_local'))
    # ekf_local.yaml fuses wheel vx+vyaw (twist) and imu yaw (orient) +
    # vyaw (avel). Nothing feeds pose or accel, so those two default_*_cov
    # values are unused there and cannot be calibrated from it.
    assert ('wheel', 'vx', 'twist') in catalog
    assert ('wheel', 'vyaw', 'twist') in catalog
    assert ('imu', 'vyaw', 'avel') in catalog
    assert {c for _, _, c in catalog} == {'twist', 'orient', 'avel'}


def test_category_value_is_the_mean_of_its_components():
    catalog = [('wheel', 'vx', 'twist'), ('wheel', 'vyaw', 'twist')]
    samples = {
        ('wheel', 'vx'): np.array([1.0, 1.0, 1.0]),
        ('wheel', 'vyaw'): np.array([3.0, 3.0, 3.0]),
    }
    _per_component, per_category = calibrate(samples, catalog)
    assert per_category['twist']['value'] == pytest.approx(2.0)


def test_calibrated_value_makes_a_clean_run_score_exactly_one():
    """The property the whole tool exists for.

    The pooled label is mean_i(residual_i^2 / R_base). Feeding back the
    calibrated R_base must yield 1.0 on the data it was fitted to -- which is
    true only if the aggregate is the MEAN of the per-component MSEs, not the
    median or the min.
    """
    catalog = [('wheel', 'vx', 'twist'), ('wheel', 'vyaw', 'twist')]
    mse = {'vx': 0.004, 'vyaw': 0.06}
    samples = {('wheel', c): np.full(101, v) for c, v in mse.items()}

    _pc, per_category = calibrate(samples, catalog)
    r_base = per_category['twist']['value']

    pooled = np.mean([mse['vx'] / r_base, mse['vyaw'] / r_base])
    assert pooled == pytest.approx(1.0)


def test_spread_between_components_is_reported():
    # One covariance per category serves every component in it, so a large
    # spread means the config layout cannot fit both -- surfaced, not hidden.
    catalog = [('wheel', 'vx', 'twist'), ('wheel', 'vyaw', 'twist')]
    samples = {
        ('wheel', 'vx'): np.array([1.0]),
        ('wheel', 'vyaw'): np.array([500.0]),
    }
    _pc, per_category = calibrate(samples, catalog)
    assert per_category['twist']['spread_ratio'] == pytest.approx(500.0)


def test_components_with_no_samples_are_skipped_not_zero_filled():
    catalog = [('wheel', 'vx', 'twist'), ('wheel', 'vyaw', 'twist')]
    samples = {('wheel', 'vx'): np.array([2.0, 2.0])}
    per_component, per_category = calibrate(samples, catalog)
    assert ('wheel', 'vyaw') not in per_component
    # A missing component must not drag the category toward zero.
    assert per_category['twist']['value'] == pytest.approx(2.0)
