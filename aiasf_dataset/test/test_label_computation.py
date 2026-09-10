"""Regression test for the bias-vs-variance label design decision: MSE must
capture a constant bias, plain Var(residual) must not (see
label_computation.py's module docstring)."""

import numpy as np

from aiasf_dataset.label_computation import (
    windowed_mse_label, windowed_variance_diagnostic, instantaneous_label,
    reliability_weight_from_label, floor_reliability_ratio,
    log_reliability_target,
)


def test_windowed_mse_captures_bias_variance_does_not():
    bias = 2.0
    noise_std = 0.05
    rng = np.random.default_rng(0)
    residuals = bias + rng.normal(0.0, noise_std, size=500)

    mse, missing = windowed_mse_label(residuals)
    var, _ = windowed_variance_diagnostic(residuals)

    assert not missing
    assert abs(mse - (bias ** 2 + noise_std ** 2)) < 0.05
    assert var < 0.02
    assert mse > 10 * var


def test_empty_window_reports_missing():
    mse, missing = windowed_mse_label(np.array([]))
    assert missing
    assert np.isnan(mse)


def test_instantaneous_label_is_squared_residual():
    assert instantaneous_label(3.0) == 9.0
    assert instantaneous_label(-3.0) == 9.0


def test_reliability_weight_monotonic_in_label():
    r_base = 0.01
    w_small_error = reliability_weight_from_label(0.01, r_base)
    w_large_error = reliability_weight_from_label(1.0, r_base)
    assert w_small_error >= w_large_error
    assert 0.0 < w_large_error <= 1.0
    assert 0.0 < w_small_error <= 1.0


def test_floor_reliability_ratio_clamps_below_nominal():
    # A "better than nominal" ratio (e.g. a parked sensor with ~zero
    # residual) is floored to 1.0 — never allowed to look super-reliable.
    assert floor_reliability_ratio(1e-9) == 1.0
    assert floor_reliability_ratio(0.5) == 1.0
    # A genuinely worse-than-nominal ratio passes through unchanged.
    assert floor_reliability_ratio(156.2) == 156.2
    assert np.isnan(floor_reliability_ratio(float('nan')))


def test_log_reliability_target_floors_the_stationary_degeneracy():
    # Design doc §6.2: a parked wheel encoder measured ratio ~1.9e-12,
    # which would log-transform to log R ~ -26.9 without the floor.
    stationary_ratio = 1.9e-12
    assert log_reliability_target(stationary_ratio) == 0.0

    # A genuine fault (large ratio) is unaffected by the floor.
    faulted_ratio = 156.2
    assert log_reliability_target(faulted_ratio) == np.log(faulted_ratio)

    assert np.isnan(log_reliability_target(float('nan')))
