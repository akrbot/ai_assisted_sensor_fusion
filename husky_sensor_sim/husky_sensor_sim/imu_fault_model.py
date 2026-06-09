"""Per-axis and per-sensor fault models for IMU simulation."""

import math
import random

# Six independent axes: three gyro, three accelerometer
AXIS_NAMES = ('gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z')
# Two sensor subsystems for spike/saturation (applied across all axes of that sensor)
SENSOR_NAMES = ('gyro', 'accel')


class AxisFaultModel:
    """
    Stateful fault model for one scalar IMU axis.

    Fault application order:
      raw → scale → static bias → drift accumulation → Gaussian noise → output
    Spike and saturation are applied at the sensor level after all axis processing.

    'dead' short-circuits the entire chain and returns 0.0 (e.g. open ADC channel).
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.noise_sigma: float = 0.0     # Gaussian noise std-dev (sensor units)
        self.bias: float = 0.0            # Constant additive offset (sensor units)
        self.scale: float = 1.0           # Multiplicative gain error (1.0 = perfect)
        self.drift_rate: float = 0.0      # Bias accumulation rate (units/s)
        self.dead: bool = False           # Force output to 0 (axis hardware failure)
        self._accumulated_drift: float = 0.0

    def process(self, value: float, dt: float) -> float:
        if self.dead:
            return 0.0
        self._accumulated_drift += self.drift_rate * dt
        v = value * self.scale + self.bias + self._accumulated_drift
        if self.noise_sigma > 0.0:
            v += random.gauss(0.0, self.noise_sigma)
        return v

    def effective_noise_sigma(self) -> float:
        """Effective 1-σ uncertainty for covariance propagation."""
        if self.dead:
            return 1000.0
        # Include static bias and drift magnitude as part of the effective uncertainty
        drift_contribution = abs(self._accumulated_drift)
        return max(self.noise_sigma, abs(self.bias) * 0.1, drift_contribution * 0.1, 1e-6)

    def reset_drift(self) -> None:
        self._accumulated_drift = 0.0


class SensorFaultModel:
    """
    Spike injection and saturation clipping applied across all axes of one sensor.

    A spike (EMI glitch, power-supply transient) affects all axes simultaneously,
    so the decision is made once per update and the same offset is added to each axis.
    Saturation reflects the physical measurement range of the ADC.
    """

    # Realistic defaults per sensor type are set in ImuFaultModel.__init__
    def __init__(self, name: str) -> None:
        self.name = name
        self.spike_enabled: bool = False
        self.spike_magnitude: float = 5.0     # sensor units
        self.spike_probability: float = 0.02  # probability per IMU update [0, 1]
        self.saturation_enabled: bool = False
        self.saturation_limit: float = math.inf  # sensor units (absolute value)

    def draw_spike_offset(self) -> float:
        """Return a spike offset for this update (0.0 when no spike fires)."""
        if self.spike_enabled and random.random() < self.spike_probability:
            sign = 1.0 if random.random() < 0.5 else -1.0
            return sign * self.spike_magnitude
        return 0.0

    def apply_saturation(self, value: float) -> float:
        if self.saturation_enabled and math.isfinite(self.saturation_limit):
            return max(-self.saturation_limit, min(self.saturation_limit, value))
        return value


class ImuFaultModel:
    """
    Full IMU fault model combining per-axis and per-sensor faults.

    Per-axis faults (independently configurable for each of the 6 axes):
      noise_sigma, bias, scale, drift_rate, dead

    Per-sensor faults (applied across all three axes of gyro or accel):
      spike_enabled / spike_magnitude / spike_probability
      saturation_enabled / saturation_limit

    Global failure modes (failure_mode):
      'none'         — per-axis faults only; nominal operation with distortions
      'dropout'      — sensor stops publishing (disconnected cable, power failure)
      'stuck'        — sensor repeats last good reading (UART timeout, firmware hang)
      'intermittent' — random message drops (flaky USB, CPU overload)
    """

    def __init__(self) -> None:
        self.enabled: bool = True
        self.failure_mode: str = 'none'
        self.intermittent_drop_prob: float = 0.0

        self.axes: dict[str, AxisFaultModel] = {
            name: AxisFaultModel(name) for name in AXIS_NAMES
        }

        self.sensors: dict[str, SensorFaultModel] = {
            name: SensorFaultModel(name) for name in SENSOR_NAMES
        }
        # Realistic saturation limits for a typical MEMS IMU (e.g. ICM-42688-P)
        self.sensors['gyro'].spike_magnitude = 2.0     # rad/s
        self.sensors['gyro'].saturation_limit = 34.9   # ±2000 deg/s in rad/s
        self.sensors['accel'].spike_magnitude = 5.0    # m/s²
        self.sensors['accel'].saturation_limit = 156.9 # ±16 g in m/s²

        # Last processed values — used for 'stuck' mode
        self._last_gyro: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_accel: tuple[float, float, float] = (0.0, 0.0, 0.0)

    # ─── public API ───────────────────────────────────────────────────────────

    def should_publish(self) -> bool:
        """Returns False when the sensor should be silent (dropout or random drop)."""
        if not self.enabled or self.failure_mode == 'dropout':
            return False
        if self.failure_mode == 'intermittent':
            return random.random() >= self.intermittent_drop_prob
        return True

    def process_gyro(
        self, gx: float, gy: float, gz: float, dt: float
    ) -> tuple[float, float, float]:
        if self.failure_mode == 'stuck':
            return self._last_gyro

        sensor = self.sensors['gyro']
        spike = sensor.draw_spike_offset()

        def _apply(axis_name: str, raw: float) -> float:
            v = self.axes[axis_name].process(raw, dt)
            return sensor.apply_saturation(v + spike)

        result = (
            _apply('gyro_x', gx),
            _apply('gyro_y', gy),
            _apply('gyro_z', gz),
        )
        self._last_gyro = result
        return result

    def process_accel(
        self, ax: float, ay: float, az: float, dt: float
    ) -> tuple[float, float, float]:
        if self.failure_mode == 'stuck':
            return self._last_accel

        sensor = self.sensors['accel']
        spike = sensor.draw_spike_offset()

        def _apply(axis_name: str, raw: float) -> float:
            v = self.axes[axis_name].process(raw, dt)
            return sensor.apply_saturation(v + spike)

        result = (
            _apply('accel_x', ax),
            _apply('accel_y', ay),
            _apply('accel_z', az),
        )
        self._last_accel = result
        return result

    def effective_gyro_sigma(self, axis: str) -> float:
        """1-σ uncertainty for covariance output; inflated on failure."""
        if not self.enabled or self.failure_mode in ('dropout', 'stuck', 'intermittent'):
            return 100.0
        return self.axes[f'gyro_{axis}'].effective_noise_sigma()

    def effective_accel_sigma(self, axis: str) -> float:
        if not self.enabled or self.failure_mode in ('dropout', 'stuck', 'intermittent'):
            return 100.0
        return self.axes[f'accel_{axis}'].effective_noise_sigma()
