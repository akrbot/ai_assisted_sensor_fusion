"""log R_hat -> w -> R_eff — RELIABILITY_MODEL_DESIGN.md §5."""

import numpy as np
import pytest

from aiasf_model.inference import (
    W_MIN, r_eff_linear_inverse, ratio_from_log, reliability_weight)


def test_nominal_prediction_gives_unit_weight():
    """log R_hat == 0 means "exactly as noisy as nominal" (§3.1)."""
    assert reliability_weight(0.0) == pytest.approx(1.0)


def test_better_than_nominal_is_clipped_to_one():
    """§5 caps w at 1.0: a sensor is never trusted MORE than its nominal R."""
    assert reliability_weight(-5.0) == pytest.approx(1.0)


def test_worse_than_nominal_reduces_the_weight():
    assert reliability_weight(np.log(4.0)) == pytest.approx(0.25)


def test_catastrophic_prediction_clips_at_the_floor():
    """The floor de-weights a failed sensor without removing it entirely."""
    assert reliability_weight(50.0) == pytest.approx(W_MIN)


def test_weight_is_monotonically_non_increasing():
    w = reliability_weight(np.linspace(-10, 10, 200))
    assert np.all(np.diff(w) <= 1e-12)


def test_r_eff_inflates_noise_for_an_unreliable_sensor():
    """R_eff = R_base / w — worse sensor, larger measurement noise (§4.3)."""
    r_base = 1e-3
    assert r_eff_linear_inverse(r_base, 0.0) == pytest.approx(r_base)
    assert r_eff_linear_inverse(r_base, np.log(4.0)) == pytest.approx(4 * r_base)
    assert r_eff_linear_inverse(r_base, 50.0) == pytest.approx(r_base / W_MIN)


def test_r_eff_is_elementwise_over_a_batch():
    r_base = np.array([1e-3, 1e-2])
    out = r_eff_linear_inverse(r_base, np.array([0.0, np.log(2.0)]))
    assert np.allclose(out, [1e-3, 2e-2])


def test_ratio_round_trips_the_log_target():
    assert ratio_from_log(np.log(156.2)) == pytest.approx(156.2)


def test_extreme_input_stays_finite():
    """The output layer is unbounded (§3.2), so the mapping must absorb
    whatever an untrained or diverged model emits without producing inf."""
    for y in (-1e3, 1e3, 0.0):
        assert np.isfinite(reliability_weight(y))
        assert np.isfinite(r_eff_linear_inverse(1e-3, y))
