"""Motion patterns are pure functions of sim time — the property the whole
reproducibility argument rests on (RELIABILITY_MODEL_DESIGN.md §4.3)."""

import math

from aiasf_scenarios.motion import (
    FIGURE8_PERIOD, FIGURE8_SPEED, IDLE_SEC, STRAIGHT_CYCLE_SEC,
    figure8, get_pattern, straight)

import pytest


@pytest.mark.parametrize('pattern', [straight, figure8])
def test_idle_lead_in_is_stationary(pattern):
    # The exporter's default feature window is 4.0 s; a window straddling t=0
    # would be half-empty and land in the dataset as a spurious transient.
    assert IDLE_SEC > 4.0
    for t in (0.0, 1.0, IDLE_SEC - 0.01):
        assert pattern(t) == (0.0, 0.0)


@pytest.mark.parametrize('pattern', [straight, figure8])
def test_deterministic(pattern):
    # Same sim time in, same command out — no clock, no state, no RNG.
    ts = [0.0, 3.2, IDLE_SEC + 1.0, 47.9, 149.99]
    assert [pattern(t) for t in ts] == [pattern(t) for t in ts]


def test_straight_never_yaws():
    assert all(straight(t * 0.1)[1] == 0.0 for t in range(1500))


def test_straight_covers_forward_pause_and_reverse():
    vs = [straight(IDLE_SEC + i * 0.05)[0]
          for i in range(int(STRAIGHT_CYCLE_SEC / 0.05))]
    assert max(vs) > 0.55        # forward hold reached
    assert min(vs) < -0.55       # reverse hold reached
    assert any(abs(v) < 1e-9 for v in vs)   # genuine standstill in the cycle


def test_straight_is_continuous_across_the_cycle_boundary():
    # A velocity step at the wrap would be a command discontinuity the robot
    # cannot follow, showing up as a fault-like transient in every run.
    before = straight(IDLE_SEC + STRAIGHT_CYCLE_SEC - 1e-6)[0]
    after = straight(IDLE_SEC + STRAIGHT_CYCLE_SEC + 1e-6)[0]
    assert abs(before - after) < 1e-3


def test_figure8_yaw_is_the_specified_sinusoid():
    v, omega = figure8(IDLE_SEC + FIGURE8_PERIOD / 4.0)
    assert v == pytest.approx(FIGURE8_SPEED)
    assert omega == pytest.approx(0.8)                     # sin(pi/2) peak
    assert figure8(IDLE_SEC)[1] == pytest.approx(0.0, abs=1e-9)
    assert figure8(IDLE_SEC + FIGURE8_PERIOD / 2.0)[1] == pytest.approx(
        0.0, abs=1e-9)
    assert figure8(IDLE_SEC + 3 * FIGURE8_PERIOD / 4.0)[1] == pytest.approx(-0.8)


def test_figure8_integrates_to_a_closed_figure():
    # Net heading change over one period is zero, so the robot traces a
    # repeating figure rather than spiralling off the world.
    dt = 0.001
    steps = int(FIGURE8_PERIOD / dt)
    yaw = sum(figure8(IDLE_SEC + i * dt)[1] for i in range(steps)) * dt
    assert abs(yaw) < 1e-3


def test_get_pattern_rejects_unknown_names():
    assert get_pattern('figure8') is figure8
    with pytest.raises(ValueError, match='unknown motion_pattern'):
        get_pattern('spiral')
