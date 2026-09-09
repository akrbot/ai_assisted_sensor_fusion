"""Zero-order-hold resampling onto a common 50 Hz timeline, and windowed
feature statistics over that timeline (PROJECT_PLAN.md §7A.2/§10.2).

This is a DIFFERENT operation from truth_interpolation.GroundTruthTrack:
ZOH resampling holds the last-arrived value at each tick (what an online
consumer would actually have seen), it does not interpolate between
samples. Arrival-rate/gap/time-since-last features only make sense against
a held-value view — do not conflate this with the true-interpolation used
for ground-truth labels.
"""

import numpy as np

RATE_HZ = 50.0
WINDOW = 200     # ticks = 4.0 s @ 50 Hz (PROJECT_PLAN.md §10.6)
STRIDE = 10      # ticks = one output row every 0.2 s


def build_timeline(t0: float, t_end: float, rate_hz: float = RATE_HZ) -> np.ndarray:
    return np.arange(t0, t_end, 1.0 / rate_hz)


def zoh_index(stamps, ticks):
    """Index of the last sample at/before each tick, -1 if none yet.
    Shared by both numeric (zoh_resample) and object-dtype (e.g. fault-state
    string/bool columns) resampling — see fault_state.py."""
    stamps = np.asarray(stamps, dtype=float)
    ticks = np.asarray(ticks, dtype=float)
    idx = np.searchsorted(stamps, ticks, side='right') - 1
    return idx


def zoh_resample(stamps, values, ticks):
    """Hold the last value at/before each tick.

    values: (N,) or (N, k). Returns:
      held          : (len(ticks),) or (len(ticks), k), NaN before first sample
      dt_since_last : (len(ticks),), NaN before first sample
      idx           : (len(ticks),) int, source-sample index held at each
                      tick (-1 if none yet) — used to count genuinely NEW
                      arrivals in a window without over-counting ZOH repeats.
    """
    stamps = np.asarray(stamps, dtype=float)
    values = np.asarray(values, dtype=float)
    ticks = np.asarray(ticks, dtype=float)

    idx = zoh_index(stamps, ticks)
    valid = idx >= 0

    shape = (len(ticks),) + values.shape[1:]
    held = np.full(shape, np.nan)
    dt_since_last = np.full(len(ticks), np.nan)
    if values.ndim == 1:
        held[valid] = values[idx[valid]]
    else:
        held[valid] = values[idx[valid], :]
    dt_since_last[valid] = ticks[valid] - stamps[idx[valid]]

    idx_out = np.where(valid, idx, -1)
    return held, dt_since_last, idx_out


class SlidingWindowFeaturizer:
    """Windowed statistics for one sensor-component's ZOH-held series."""

    def __init__(self, prefix: str, nominal_period_sec: float,
                 eps_stuck: float = 1e-8, window: int = WINDOW,
                 rate_hz: float = RATE_HZ):
        self.prefix = prefix
        self.nominal_period = nominal_period_sec
        self.eps_stuck = eps_stuck
        self.window = window
        self.rate_hz = rate_hz

    def features_at(self, k: int, held_z: np.ndarray, dt_since_last: np.ndarray,
                     idx: np.ndarray, held_nu=None) -> dict:
        """Aggregate ticks [k-window+1, k]. Returns None if the window isn't
        full yet, or if there is no data anywhere in the window."""
        if k < self.window - 1:
            return None
        lo = k - self.window + 1
        z_win = held_z[lo:k + 1]
        dt_win = dt_since_last[lo:k + 1]
        if np.all(np.isnan(z_win)):
            return None

        p = self.prefix
        feats = {}
        feats[f'{p}_mean'] = float(np.nanmean(z_win))
        feats[f'{p}_var'] = float(np.nanvar(z_win))
        feats[f'{p}_min'] = float(np.nanmin(z_win))
        feats[f'{p}_max'] = float(np.nanmax(z_win))
        feats[f'{p}_range'] = feats[f'{p}_max'] - feats[f'{p}_min']

        d1 = np.diff(z_win)
        d2 = np.diff(z_win, n=2)
        feats[f'{p}_jerk_mean_abs'] = float(np.nanmean(np.abs(d1))) if d1.size else 0.0
        feats[f'{p}_jerk_max_abs'] = float(np.nanmax(np.abs(d1))) if d1.size else 0.0
        feats[f'{p}_accel_mean_abs'] = float(np.nanmean(np.abs(d2))) if d2.size else 0.0

        feats[f'{p}_stuck_flag'] = float(feats[f'{p}_var'] < self.eps_stuck)

        worst_gap = float(np.nanmax(dt_win)) if not np.all(np.isnan(dt_win)) else float('nan')
        feats[f'{p}_time_since_last'] = float(dt_since_last[k])
        feats[f'{p}_worst_gap'] = worst_gap
        feats[f'{p}_gap_flag'] = float(
            np.isfinite(worst_gap) and worst_gap > 3.0 * self.nominal_period)

        # Count genuinely new arrivals in the window via the ZOH source index,
        # not non-NaN ticks (which over-counts held/repeated values).
        idx_lo = idx[lo - 1] if lo > 0 else -1
        idx_hi = idx[k]
        n_new = max(0, idx_hi - idx_lo) if idx_hi >= 0 else 0
        window_duration = self.window / self.rate_hz
        feats[f'{p}_arrival_rate'] = n_new / window_duration

        if held_nu is not None:
            nu_win = held_nu[lo:k + 1]
            feats[f'{p}_nu_mean'] = float(np.nanmean(nu_win))
            feats[f'{p}_nu_var'] = float(np.nanvar(nu_win))

        return feats


def saturation_flag(z_win: np.ndarray, limit: float) -> float:
    """Fraction of window samples within 5% of a physical saturation limit.
    `limit` should come from the sensor's known physical range where
    available; otherwise this is a documented approximation, not measured."""
    if not np.isfinite(limit) or limit <= 0.0:
        return 0.0
    z_win = z_win[~np.isnan(z_win)]
    if z_win.size == 0:
        return 0.0
    return float(np.mean(np.abs(z_win) > 0.95 * limit))
