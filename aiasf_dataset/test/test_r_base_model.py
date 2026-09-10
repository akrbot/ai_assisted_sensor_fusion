"""Motion-conditioned R_base. The properties pinned here are the ones that
make the label mean 'how degraded is this sensor' instead of 'how hard is it
turning' (MVP_EXECUTION_PLAN.md §5.1)."""

import numpy as np

import pytest

from aiasf_dataset.r_base_model import (
    MIN_INTERCEPT, RBaseModel, fit_component)


def test_recovers_a_known_affine_relationship():
    omega_sq = np.linspace(0.0, 0.8, 400)
    mse = 0.002 + 0.05 * omega_sq
    a, b = fit_component(mse, omega_sq)

    # Coarse-to-fine grid search, so exact parameter recovery is not the
    # contract. What matters for R_base is that the RATIO is flat and centred
    # at 1 across the whole motion range — assert that directly.
    assert a == pytest.approx(0.002, rel=0.05)
    assert b == pytest.approx(0.05, rel=0.05)

    ratio = mse / (a + b * omega_sq)
    assert np.median(ratio) == pytest.approx(1.0, rel=1e-9)
    assert np.max(np.abs(ratio - 1.0)) < 0.05


def test_fits_across_fourteen_orders_of_magnitude():
    """The real data's dynamic range, which is what broke the first fit.

    Clean wheel_vyaw MSE runs from ~2e-15 driving straight to ~4e-01
    mid-turn. A least-squares fit on raw values put the intercept 5 orders too
    high and left a 21x straight-vs-figure8 gap; a log-space objective must
    keep both ends calibrated.
    """
    omega_sq = np.concatenate([
        np.full(2000, 0.0),                       # straight: the 1e-15 floor
        np.random.default_rng(2).uniform(0.05, 0.8, 2000),   # turning
    ])
    mse = 2e-15 + 0.5 * omega_sq

    a, b = fit_component(mse, omega_sq)
    ratio = mse / (a + b * omega_sq)

    straight = np.median(ratio[omega_sq == 0.0])
    turning = np.median(ratio[omega_sq > 0.05])
    assert straight == pytest.approx(1.0, rel=0.1)
    assert turning == pytest.approx(1.0, rel=0.1)


def test_clean_data_scores_median_one():
    """The whole point: a fault-free run must sit at 1.0 at ANY motion."""
    rng = np.random.default_rng(0)
    omega_sq = rng.uniform(0.0, 0.8, 4000)
    # Right-skewed, exactly like real windowed residual MSE — this is what
    # drags a least-squares fit above the typical clean window.
    mse = (0.002 + 0.05 * omega_sq) * rng.lognormal(0.0, 0.6, omega_sq.size)

    a, b = fit_component(mse, omega_sq)
    ratio = mse / (a + b * omega_sq)
    assert np.median(ratio) == pytest.approx(1.0, rel=1e-9)


def test_calibration_is_flat_across_the_motion_range():
    """A constant R_base fails precisely here: low-|omega| windows score far
    below 1 and high-|omega| windows far above, which is the measured
    straight-vs-figure8 gap. The conditioned model must not."""
    rng = np.random.default_rng(1)
    omega_sq = rng.uniform(0.0, 0.8, 6000)
    mse = (0.002 + 0.05 * omega_sq) * rng.lognormal(0.0, 0.4, omega_sq.size)
    a, b = fit_component(mse, omega_sq)
    ratio = mse / (a + b * omega_sq)

    low = np.median(ratio[omega_sq < 0.1])
    high = np.median(ratio[omega_sq > 0.6])
    assert low == pytest.approx(1.0, abs=0.15)
    assert high == pytest.approx(1.0, abs=0.15)

    # And the same data under a single constant is badly miscalibrated —
    # the failure this model exists to fix.
    flat = mse / np.median(mse)
    assert np.median(flat[omega_sq < 0.1]) < 0.6
    assert np.median(flat[omega_sq > 0.6]) > 1.4


def test_negative_slope_falls_back_to_flat():
    # Nominal error improving with rotation is a fit artifact, not physics;
    # a negative slope would drive R_base negative at high |omega|.
    omega_sq = np.linspace(0.0, 0.8, 200)
    mse = 0.05 - 0.04 * omega_sq
    a, b = fit_component(mse, omega_sq)
    assert b == 0.0
    assert a == pytest.approx(float(np.median(mse)))


def test_intercept_never_goes_non_positive():
    omega_sq = np.linspace(0.4, 0.8, 200)
    mse = -0.01 + 0.5 * omega_sq        # extrapolates below zero at omega=0
    a, b = fit_component(mse, omega_sq)
    assert a >= MIN_INTERCEPT
    assert b > 0.0
    assert RBaseModel({'c': (a, b)}).evaluate('c', 0.0) > 0.0


def test_evaluate_raises_for_an_unfitted_component():
    # A silent fallback to a constant would put some rows of one column on a
    # conditioned denominator and others on a flat one — unfixable later.
    model = RBaseModel({'wheel_vx': (1e-3, 2e-2)})
    with pytest.raises(KeyError, match='no R_base model'):
        model.evaluate('wheel_vyaw', 0.5)


def test_round_trips_through_json(tmp_path):
    model = RBaseModel({'wheel_vx': (1e-3, 2e-2), 'imu_vyaw': (5e-4, 1e-2)},
                       meta={'fitted_on': ['a.csv']})
    path = model.save(tmp_path / 'm.json')
    back = RBaseModel.load(path)
    assert back.coeffs == model.coeffs
    assert back.evaluate('wheel_vx', 0.5) == model.evaluate('wheel_vx', 0.5)


def test_rejects_an_unknown_model_kind(tmp_path):
    path = tmp_path / 'bad.json'
    path.write_text('{"kind": "quadratic_speed", "coefficients": {}}')
    with pytest.raises(ValueError, match='unsupported R_base model kind'):
        RBaseModel.load(path)
