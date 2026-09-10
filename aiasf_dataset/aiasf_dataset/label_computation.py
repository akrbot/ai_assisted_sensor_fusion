"""Error-derived oracle-R labels (PROJECT_PLAN.md §10.2).

Ground truth for the reliability model is derived from the actual
measurement error against interpolated Gazebo truth, never from the
injector's self-reported/injected covariance (that's the "cheat", §2.2).

Two label formulas exist for the windowed target, and the choice between
them is NOT cosmetic:

    Var(residual) over a window is blind to a constant bias, since
    Var(X + c) = Var(X) for any constant c. A sensor with a steady bias and
    otherwise-normal noise has near-zero residual VARIANCE despite being
    consistently wrong — training on Var(residual) would teach the model
    to ignore bias/drift faults entirely.

    mean(residual^2) (MSE) decomposes as bias^2 + variance, so it rises
    when a sensor is biased even if its noise spread hasn't changed. This
    is the quantity that actually reflects "how wrong is this sensor right
    now," so it is the PRIMARY TRAINING TARGET. Var(residual) is kept only
    as a `diag_`-prefixed analysis column, never fed to training.
"""

import numpy as np


def residual(z_i: float, H_row: np.ndarray, x_true: np.ndarray) -> float:
    """residual = z_i - (H_row @ x_true), in the same measurement space H
    was built in (see kalmanfilters.ros_helpers.measurement_from_odom/imu)."""
    return float(z_i - H_row @ x_true)


def instantaneous_label(residual_i: float) -> float:
    """label_R_inst = residual^2 — the single-sample squared error."""
    return residual_i ** 2


def windowed_mse_label(residual_samples: np.ndarray):
    """PRIMARY TRAINING TARGET: mean(residual^2) over the raw (native-rate)
    residual samples that fell inside the trailing window.

    Deliberately computed over the native-rate samples, not the
    zero-order-held per-tick values used for features — holding a stale
    value across many 50 Hz ticks would duplicate it and bias the mean.

    Returns (value, missing): missing=True (value=nan) when zero samples
    fell in the window (e.g. a dropout longer than the window) — never
    fabricate a stale label.
    """
    residual_samples = np.asarray(residual_samples, dtype=float)
    if residual_samples.size == 0:
        return float('nan'), True
    return float(np.mean(residual_samples ** 2)), False


def windowed_variance_diagnostic(residual_samples: np.ndarray):
    """DIAGNOSTIC ONLY — never a training label. See module docstring for
    why Var(residual) is blind to bias/drift."""
    residual_samples = np.asarray(residual_samples, dtype=float)
    if residual_samples.size == 0:
        return float('nan'), True
    return float(np.var(residual_samples)), False


def reliability_weight_from_label(label_R_win: float, R_base: float,
                                   w_min: float = 0.05) -> float:
    """w = clamp(R_base / label_R_win, w_min, 1.0) — the inverse of the
    R_eff = R_base / w mapping (PROJECT_PLAN.md §4.3). R_base is the
    sensor's NOMINAL/clean covariance (never the noisy message's
    self-reported covariance field)."""
    if not np.isfinite(label_R_win) or label_R_win <= 0.0:
        return 1.0
    return float(np.clip(R_base / label_R_win, w_min, 1.0))


def floor_reliability_ratio(ratio: float, floor: float = 1.0) -> float:
    """Decision 1 (RELIABILITY_MODEL_DESIGN.md §7): a sensor is never scored
    as MORE reliable than its nominal spec. `ratio` is the dimensionless
    per-sensor combined label (residual^2 already normalized by its own
    R_base, so ratio=1 means "exactly nominal"). Without this floor, a
    parked/stationary sensor has near-zero residual and near-zero ratio,
    which log-transforms to a large negative "better than nominal" value
    (measured: log R = -26.91 for a stuck-at-zero wheel encoder while
    parked) — indistinguishable in the raw features from the same encoder
    stuck-at-zero while the robot is actually moving (a real fault). Flooring
    at 1.0 removes that spurious tail while keeping every row in training."""
    if not np.isfinite(ratio):
        return float('nan')
    return max(ratio, floor)


def log_reliability_target(ratio: float, floor: float = 1.0) -> float:
    """log(R_hat) training target for the MLP/GRU heads
    (RELIABILITY_MODEL_DESIGN.md §3.1) — unclamped except for Decision 1's
    floor, applied here before the log so the floor is a single,
    reviewable point rather than duplicated wherever this label is
    consumed."""
    floored = floor_reliability_ratio(ratio, floor)
    if not np.isfinite(floored):
        return float('nan')
    return float(np.log(floored))
