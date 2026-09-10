"""Motion-conditioned `R_base` — the nominal residual power of a HEALTHY sensor.

`R_base` is the denominator of every training target
(`label = mean(residual^2) / R_base`), and it was a per-category constant. Four
clean, fault-free runs show that cannot work: the clean residual is governed by
how hard the robot is turning, not by sensor health
(MVP_EXECUTION_PLAN.md 5.1).

  * clean `twist` calibrates to 4.5e-05 on `straight` and 5.3e-02 on
    `figure8` -- a factor of 1160 with no fault anywhere;
  * within clean `figure8` alone, windowed residual MSE correlates +0.88 with
    yaw-rate^2, its median rising 7.4x across the |omega| range.

Against that, an 8x change in injected wheel bias moves the label ~7%. A
constant denominator therefore encodes the motion, not the fault -- which is
also the unexplained cause of RELIABILITY_MODEL_DESIGN.md 3.2's "77.6% of
wheel w at the floor" (the low-|omega| population) and 6.1's "median ~156x
nominal" (the high-|omega| population).

So `R_base` becomes an affine function of yaw-rate power, fitted per COMPONENT
(not per category -- `wheel_vx` and `wheel_vyaw` calibrate 19x apart):

    R_base_i(w) = a_i + b_i * mean(omega^2)

`a_i` is the standstill/straight-line noise floor, `b_i` the motion-induced
term. A clean run then scores ~1.0 at any motion, which is what makes the
label mean "how degraded is this sensor" rather than "how hard is it turning".

CONDITIONING VARIABLE. `omega` is GROUND-TRUTH yaw rate, taken at each
residual's own timestamp. It must be fault-independent: conditioning on the
measured yaw rate would let a yaw-rate fault inflate its own denominator and
partly cancel itself out of the label. Ground truth is available offline,
which is where labels are computed. At inference an EKF substitutes its own
fused |omega| estimate -- fused across sensors, so a single failing sensor
does not swing it.
"""

import json
import os

import numpy as np

# Floor for the fitted intercept, guarding division by zero and nothing else.
# It must stay well below any physically plausible residual power: clean
# wheel_vyaw MSE reaches 2e-15 driving straight, and an earlier value of 1e-12
# clamped the intercept 500x above that true floor, which silently
# de-calibrated every straight-line window (they scored 0.002 instead of 1.0).
MIN_INTERCEPT = 1e-30


def fit_component(mse, omega_sq):
    """(a, b) for `R_base = a + b * omega_sq`, fitted in LOG space.

    Fitted in log space, and that is the whole difficulty. Clean windowed
    residual MSE for `wheel_vyaw` spans **14 orders of magnitude** (2.2e-15 on
    a straight line to 3.6e-01 mid-turn), because a skid-steer robot's wheel
    odometry is near-exact when driving straight and badly wrong while
    slipping through a turn. Ordinary least squares on those raw values is
    dominated entirely by the top of the range: the first version of this fit
    returned an intercept of 2.2e-03 where the true straight-line floor is
    ~4e-08, which left clean straight runs scoring 0.15 and clean figure8 runs
    3.12 -- still a 21x motion gap, when the whole point was to remove it.

    So the objective is `median |log(mse) - log(a + b*omega_sq)|`:

      * log space gives every decade equal weight, so the 1e-15 floor and the
        1e-01 turns both constrain the fit;
      * the median (an L1 objective) is robust to the right tail, and
        minimizing it centres the log-ratio distribution on zero -- which is
        exactly the "clean data scores 1.0" property we want.

    Optimized by coarse-to-fine grid search rather than scipy: two positive
    parameters on a smooth objective need no more than that, and
    `aiasf_dataset/README.md` 2 documents this workspace's sensitivity to
    pulling in new numeric dependencies.

    b is clamped at 0 rather than allowed negative: a sensor whose nominal
    error *improves* with rotation is not a physical model, it is a fit
    artifact, and a negative slope drives R_base negative at high |omega|.
    """
    mse = np.asarray(mse, dtype=float)
    omega_sq = np.asarray(omega_sq, dtype=float)
    ok = np.isfinite(mse) & np.isfinite(omega_sq) & (mse > 0.0)
    mse, omega_sq = mse[ok], omega_sq[ok]
    if mse.size < 2:
        raise ValueError('need at least 2 finite positive samples to fit')

    log_mse = np.log(mse)

    def cost(a, b):
        pred = a + b * omega_sq
        if not np.all(pred > 0.0):
            return np.inf
        return float(np.median(np.abs(log_mse - np.log(pred))))

    # Bracket the search by the data itself rather than by fixed constants, so
    # a component with a very different scale still gets a usable grid.
    lo, hi = np.log10(mse.min()), np.log10(mse.max())
    a_grid = np.logspace(lo - 1.0, hi + 1.0, 60)
    span = max(omega_sq.max(), 1e-9)
    b_grid = np.concatenate([[0.0], np.logspace(lo - 1.0 - np.log10(span),
                                                hi + 1.0 - np.log10(span), 60)])

    best = (float(np.median(mse)), 0.0)
    best_cost = cost(*best)
    # Each pass narrows the bracket around the incumbent, so the grid actually
    # converges instead of re-searching the same width; the last pass resolves
    # to ~0.1% in each parameter.
    for half_width in (None, 0.5, 0.05, 0.005):
        if half_width is not None:
            a0, b0 = best
            a_grid = np.logspace(np.log10(max(a0, MIN_INTERCEPT)) - half_width,
                                 np.log10(max(a0, MIN_INTERCEPT)) + half_width,
                                 40)
            b_grid = (np.concatenate([[0.0],
                                      np.logspace(np.log10(b0) - half_width,
                                                  np.log10(b0) + half_width,
                                                  40)])
                      if b0 > 0 else np.array([0.0]))
        for a in a_grid:
            for b in b_grid:
                c = cost(a, b)
                if c < best_cost:
                    best_cost, best = c, (a, b)

    a, b = best
    return _median_calibrate(max(float(a), MIN_INTERCEPT), max(float(b), 0.0),
                             mse, omega_sq)


def _median_calibrate(a, b, mse, omega_sq):
    """Scale (a, b) so `median(mse / R_base) == 1`, preserving the shape."""
    pred = a + b * omega_sq
    usable = np.isfinite(pred) & (pred > 0)
    if not usable.any():
        return a, b
    scale = float(np.median(mse[usable] / pred[usable]))
    if not np.isfinite(scale) or scale <= 0.0:
        return a, b
    return max(a * scale, MIN_INTERCEPT), max(b * scale, 0.0)


class RBaseModel:
    """Per-component `R_base(omega^2)`, persisted alongside the dataset."""

    def __init__(self, coeffs, meta=None):
        # {'wheel_vx': (a, b), ...}
        self.coeffs = {k: (float(a), float(b)) for k, (a, b) in coeffs.items()}
        self.meta = meta or {}

    def __contains__(self, component):
        return component in self.coeffs

    def evaluate(self, component, omega_sq):
        """R_base for one component at a given mean omega^2.

        Raises rather than falling back to a constant: a silent fallback would
        put some rows on a conditioned denominator and others on a flat one,
        inside the same column, which is unfixable after the fact.
        """
        try:
            a, b = self.coeffs[component]
        except KeyError:
            raise KeyError(
                f'no R_base model for component {component!r}; '
                f'fitted components: {sorted(self.coeffs)}') from None
        return max(a + b * float(omega_sq), MIN_INTERCEPT)

    def to_dict(self):
        return {
            'kind': 'affine_yawrate_sq',
            'formula': 'R_base = a + b * mean(gt_yawrate^2)',
            'coefficients': {k: {'a': a, 'b': b}
                             for k, (a, b) in self.coeffs.items()},
            'meta': self.meta,
        }

    def save(self, path):
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @classmethod
    def load(cls, path):
        with open(os.path.expanduser(path)) as f:
            doc = json.load(f)
        if doc.get('kind') != 'affine_yawrate_sq':
            raise ValueError(f'unsupported R_base model kind {doc.get("kind")!r}')
        coeffs = {k: (v['a'], v['b'])
                  for k, v in doc['coefficients'].items()}
        return cls(coeffs, doc.get('meta'))
