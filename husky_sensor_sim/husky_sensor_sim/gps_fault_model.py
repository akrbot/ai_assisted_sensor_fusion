"""Per-axis and per-sensor fault models for GPS (NavSatFix) simulation."""

import math
import random

# Three independent measurement axes of a GPS fix.
AXIS_NAMES = ('latitude', 'longitude', 'altitude')

# Conversion between metres and degrees of latitude/longitude near the datum.
# 1 deg latitude ≈ 111_320 m everywhere; longitude scales by cos(latitude).
_M_PER_DEG_LAT = 111_320.0


def _m_per_deg_lon(latitude_deg: float) -> float:
    return _M_PER_DEG_LAT * max(math.cos(math.radians(latitude_deg)), 1e-6)


class AxisFaultModel:
    """
    Stateful fault model for one scalar GPS axis.

    All faults are expressed in **metres** (intuitive for GPS error budgets);
    the injector node converts the metric offset to degrees for lat/lon.

    Fault application order:
      raw → static bias → drift accumulation → Gaussian noise → output
    Spikes (multipath) and sudden jumps are applied at the sensor level.

    'dead' freezes the axis at its last good value (e.g. a stuck channel).
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.noise_sigma: float = 0.0   # Gaussian noise std-dev (metres)
        self.bias: float = 0.0          # Constant additive offset (metres)
        self.drift_rate: float = 0.0    # Bias accumulation rate (metres/s)
        self.dead: bool = False         # Freeze axis at last good value
        self._accumulated_drift: float = 0.0
        self._last_value: float = 0.0

    def process(self, value: float, dt: float) -> float:
        if self.dead:
            return self._last_value
        self._accumulated_drift += self.drift_rate * dt
        v = value + self.bias + self._accumulated_drift
        if self.noise_sigma > 0.0:
            v += random.gauss(0.0, self.noise_sigma)
        self._last_value = v
        return v

    def effective_noise_sigma(self) -> float:
        """Effective 1-σ uncertainty (metres) for covariance propagation."""
        if self.dead:
            return 1000.0
        drift_contribution = abs(self._accumulated_drift)
        return max(self.noise_sigma, abs(self.bias) * 0.5, drift_contribution * 0.5, 0.1)

    def reset_drift(self) -> None:
        self._accumulated_drift = 0.0


class SensorFaultModel:
    """
    Multipath spikes and sudden position jumps applied across the horizontal axes.

    A multipath spike (signal reflection off buildings) produces a brief, large
    horizontal error. A jump (loss of RTK fix, datum switch) shifts the reported
    position by a sustained offset until cleared.
    """

    def __init__(self) -> None:
        self.spike_enabled: bool = False
        self.spike_magnitude: float = 10.0    # metres — multipath glitch amplitude
        self.spike_probability: float = 0.02  # probability per fix [0, 1]

        self.jump_enabled: bool = False
        self.jump_magnitude: float = 20.0     # metres — sustained position offset
        self.jump_probability: float = 0.0    # probability per fix of a new jump
        self._jump_offset: tuple[float, float] = (0.0, 0.0)

    def draw_spike_offset(self) -> tuple[float, float]:
        """Transient horizontal (east, north) spike offset for this fix."""
        if self.spike_enabled and random.random() < self.spike_probability:
            ang = random.uniform(0.0, 2.0 * math.pi)
            return (self.spike_magnitude * math.cos(ang),
                    self.spike_magnitude * math.sin(ang))
        return (0.0, 0.0)

    def jump_offset(self) -> tuple[float, float]:
        """Sustained horizontal (east, north) jump offset (re-drawn on trigger)."""
        if not self.jump_enabled:
            self._jump_offset = (0.0, 0.0)
            return (0.0, 0.0)
        if self.jump_probability > 0.0 and random.random() < self.jump_probability:
            ang = random.uniform(0.0, 2.0 * math.pi)
            self._jump_offset = (self.jump_magnitude * math.cos(ang),
                                 self.jump_magnitude * math.sin(ang))
        return self._jump_offset


class GpsFaultModel:
    """
    Full GPS fault model combining per-axis and per-sensor faults.

    Per-axis faults (latitude / longitude / altitude, all in metres):
      noise_sigma, bias, drift_rate, dead

    Per-sensor (horizontal) faults:
      spike_enabled / spike_magnitude / spike_probability   (multipath)
      jump_enabled  / jump_magnitude  / jump_probability     (RTK loss / datum shift)

    Global failure modes (failure_mode):
      'none'         — per-axis faults only; nominal operation with distortions
      'dropout'      — receiver stops publishing (antenna disconnected, no sky view)
      'stuck'        — last fix repeated indefinitely (firmware hang)
      'intermittent' — random fix drops (urban canyon, partial sky obstruction)
    """

    def __init__(self) -> None:
        self.enabled: bool = True
        self.failure_mode: str = 'none'
        self.intermittent_drop_prob: float = 0.0

        self.axes: dict[str, AxisFaultModel] = {
            name: AxisFaultModel(name) for name in AXIS_NAMES
        }
        self.sensor = SensorFaultModel()

        # Last processed fix — used for 'stuck' mode.
        self._last_fix: tuple[float, float, float] | None = None

    # ─── public API ───────────────────────────────────────────────────────────

    def should_publish(self) -> bool:
        """False when the receiver should be silent (dropout or random drop)."""
        if not self.enabled or self.failure_mode == 'dropout':
            return False
        if self.failure_mode == 'intermittent':
            return random.random() >= self.intermittent_drop_prob
        return True

    def process_fix(
        self, lat: float, lon: float, alt: float, dt: float
    ) -> tuple[float, float, float]:
        """
        Apply faults to a (latitude, longitude, altitude) fix in degrees/metres.

        Horizontal metric offsets (bias, drift, noise, spike, jump) are converted
        to degrees using the local metres-per-degree scale at this latitude.
        """
        if self.failure_mode == 'stuck' and self._last_fix is not None:
            return self._last_fix

        m_per_lon = _m_per_deg_lon(lat)

        # Per-axis processing operates in metres relative to the raw fix.
        d_lat_m = self.axes['latitude'].process(0.0, dt)
        d_lon_m = self.axes['longitude'].process(0.0, dt)
        alt_out = alt + self.axes['altitude'].process(0.0, dt)

        # Horizontal multipath spike + sustained jump (east = lon, north = lat).
        spike_e, spike_n = self.sensor.draw_spike_offset()
        jump_e, jump_n = self.sensor.jump_offset()

        d_lat_m += spike_n + jump_n
        d_lon_m += spike_e + jump_e

        lat_out = lat + d_lat_m / _M_PER_DEG_LAT
        lon_out = lon + d_lon_m / m_per_lon

        result = (lat_out, lon_out, alt_out)
        self._last_fix = result
        return result

    def effective_sigma(self, axis: str) -> float:
        """1-σ uncertainty (metres) for covariance output; inflated on failure."""
        if not self.enabled or self.failure_mode in ('dropout', 'stuck', 'intermittent'):
            return 100.0
        base = self.axes[axis].effective_noise_sigma()
        # Multipath / jumps raise the effective horizontal uncertainty.
        if axis in ('latitude', 'longitude'):
            if self.sensor.spike_enabled:
                base = max(base, self.sensor.spike_magnitude * 0.5)
            if self.sensor.jump_enabled:
                base = max(base, self.sensor.jump_magnitude * 0.5)
        return base
