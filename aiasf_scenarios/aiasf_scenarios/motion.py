"""Open-loop motion patterns, parameterized by sim time only.

Every pattern is a pure function of elapsed sim seconds -> (v, omega). Nothing
here reads the clock, the odometry or any other feedback, which is the whole
point: two runs of the same pattern issue the identical /cmd_vel sequence at
the identical sim timestamps, so a difference between their bags comes from the
injected fault and not from the driving (RELIABILITY_MODEL_DESIGN.md 4.3).

Closing the loop on odometry would defeat that -- under a wheel fault the
controller would steer differently, and the motion itself would become a
function of the fault we are trying to measure.

Both patterns open with IDLE_SEC of standstill so the exporter's 4.0 s feature
window is fully populated before the robot moves; a window straddling t=0 is
half-empty and would land in the dataset as a spurious transient.
"""

import math

# Standstill lead-in. Must exceed the exporter's --window-sec (default 4.0).
IDLE_SEC = 5.0

STRAIGHT_SPEED = 0.6        # m/s
FIGURE8_SPEED = 0.5         # m/s
FIGURE8_YAW_AMPLITUDE = 0.8  # rad/s
FIGURE8_PERIOD = 20.0        # s

# (duration, v_start, v_end) -- linearly interpolated, repeated forever.
# accelerate / hold / decelerate / pause / reverse / pause, 20 s per cycle.
_STRAIGHT_CYCLE = (
    (3.0, 0.0, STRAIGHT_SPEED),
    (5.0, STRAIGHT_SPEED, STRAIGHT_SPEED),
    (3.0, STRAIGHT_SPEED, 0.0),
    (2.0, 0.0, 0.0),
    (1.0, 0.0, -STRAIGHT_SPEED),
    (4.0, -STRAIGHT_SPEED, -STRAIGHT_SPEED),
    (1.0, -STRAIGHT_SPEED, 0.0),
    (1.0, 0.0, 0.0),
)
STRAIGHT_CYCLE_SEC = sum(seg[0] for seg in _STRAIGHT_CYCLE)


def straight(t: float) -> tuple:
    """Longitudinal-only cycle: accelerate, hold, decelerate, pause, reverse.

    Yaw rate is always zero, so the wheel-odometry heading estimate is only
    excited by fault-induced left/right asymmetry -- which makes a per-wheel
    bias or scale fault maximally visible.
    """
    if t < IDLE_SEC:
        return 0.0, 0.0
    phase = (t - IDLE_SEC) % STRAIGHT_CYCLE_SEC
    for duration, v0, v1 in _STRAIGHT_CYCLE:
        if phase < duration:
            return v0 + (v1 - v0) * (phase / duration), 0.0
        phase -= duration
    return 0.0, 0.0  # unreachable; guards float drift at the cycle boundary


def figure8(t: float) -> tuple:
    """Constant forward speed with sinusoidal yaw -- a smooth figure of eight.

    Sustained rotation is what makes gyro faults observable, and the continuous
    curvature keeps wheel odometry and IMU disagreeing in a way a straight line
    never does. This is the pattern the T5 pilot uses.
    """
    if t < IDLE_SEC:
        return 0.0, 0.0
    phase = t - IDLE_SEC
    omega = FIGURE8_YAW_AMPLITUDE * math.sin(2.0 * math.pi * phase / FIGURE8_PERIOD)
    return FIGURE8_SPEED, omega


CIRCLE_SPEED = 0.5      # m/s
CIRCLE_YAW_RATE = 0.25  # rad/s -> radius 2 m, one lap every ~25 s


def circle(t: float) -> tuple:
    """Constant speed and constant yaw rate: a 2 m radius circle to the left.

    Demo pattern (demo/demo_live.sh), not part of the training matrix. Starting
    at the origin facing +x, the circle is centred at (0, 2), which keeps the
    robot well clear of the warehouse shelves.
    """
    if t < IDLE_SEC:
        return 0.0, 0.0
    return CIRCLE_SPEED, CIRCLE_YAW_RATE


PATTERNS = {
    'straight': straight,
    'figure8': figure8,
    'circle': circle,
}


def get_pattern(name: str):
    """Look up a pattern by name, with a listing in the error, not a KeyError."""
    try:
        return PATTERNS[name]
    except KeyError:
        raise ValueError(
            f'unknown motion_pattern {name!r}; '
            f'known patterns: {sorted(PATTERNS)}') from None
