"""Per-encoder fault injection model for wheel odometry simulation."""

import math
import random


class EncoderFaultModel:
    """
    Stateful fault model for a single wheel encoder.

    Fault application order (when failure_mode == 'none'):
      raw → scale → bias → gaussian noise → spike → output

    Failure modes short-circuit the above:
      'dropout' → always returns 0.0 (no signal)
      'stuck'   → returns the value frozen at the moment failure was activated
    """

    def __init__(self, name: str) -> None:
        self.name = name

        # Master kill-switch: False forces dropout immediately regardless of failure_mode
        self.enabled: bool = True

        # Continuous distortions
        self.noise_sigma: float = 0.0       # Gaussian noise std (rad/s)
        self.bias: float = 0.0              # Constant additive offset (rad/s)
        self.scale: float = 1.0             # Multiplicative gain error

        # Spike injection
        self.spike_enabled: bool = False
        self.spike_magnitude: float = 5.0   # rad/s — magnitude of each spike
        self.spike_probability: float = 0.05  # probability per update [0, 1]

        # Discrete failure mode: 'none' | 'dropout' | 'stuck'
        self.failure_mode: str = 'none'

        self._last_output: float = 0.0   # last value returned (pre-fault capture)
        self._stuck_value: float = 0.0   # frozen when failure_mode switches to 'stuck'

    # ─── public API ───────────────────────────────────────────────────────

    def process(self, omega: float) -> float:
        """
        Apply all active fault models to raw encoder velocity omega (rad/s).
        Returns the faulted encoder reading seen by the odometry algorithm.
        """
        if not self.enabled:
            return 0.0

        if self.failure_mode == 'dropout':
            return 0.0

        if self.failure_mode == 'stuck':
            return self._stuck_value

        # --- continuous distortions ---
        value = omega * self.scale + self.bias

        if self.noise_sigma > 0.0:
            value += random.gauss(0.0, self.noise_sigma)

        if self.spike_enabled and random.random() < self.spike_probability:
            sign = 1.0 if random.random() < 0.5 else -1.0
            value += sign * self.spike_magnitude

        self._last_output = value
        return value

    def capture_stuck_value(self) -> None:
        """
        Freeze the stuck value at the last reported output.
        Call this just before setting failure_mode = 'stuck' so the encoder
        freezes at a realistic reading rather than at 0.
        """
        self._stuck_value = self._last_output

    def effective_noise_sigma(self) -> float:
        """Return the effective noise sigma for covariance propagation.
        Returns a large value when the encoder is failed/unreliable."""
        if not self.enabled or self.failure_mode in ('dropout', 'stuck'):
            return 20.0   # effectively infinite uncertainty
        return self.noise_sigma
