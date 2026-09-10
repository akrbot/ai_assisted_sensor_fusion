#!/usr/bin/env python3
"""
GPS fault injection node for Husky sensor simulation.

Subscribes to an incoming NavSatFix topic, applies configurable per-axis and
horizontal fault models, then republishes to a separate noisy topic.

All fault parameters are live-adjustable via ros2 param set — no restart needed.

Fault modes (set via the 'failure_mode' parameter):
  none         — continuous distortions only (noise, bias, drift, multipath, jumps)
  dropout      — receiver goes silent (antenna disconnected, no sky view)
  stuck        — repeats the last received fix (firmware hang)
  intermittent — random fix drops (set intermittent_drop_prob, e.g. 0.3 = 30%)

Per-axis faults (latitude, longitude, altitude — all in METRES):
  noise_sigma  — Gaussian noise std-dev
  bias         — constant additive offset
  drift_rate   — bias accumulation rate per second (ionospheric / clock drift)
  dead         — freezes the axis at its last value

Horizontal (multipath / jump) faults:
  spike_enabled / spike_magnitude / spike_probability   (multipath glitches)
  jump_enabled  / jump_magnitude  / jump_probability      (RTK loss / datum shift)

Quick examples:
  # Kill the receiver (antenna unplugged)
  ros2 param set /gps_fault_injector failure_mode dropout

  # 5 m east bias (slow ionospheric error)
  ros2 param set /gps_fault_injector longitude.bias 5.0

  # Position drift at 0.2 m/s (loss of differential correction)
  ros2 param set /gps_fault_injector latitude.drift_rate 0.2

  # Urban-canyon multipath spikes
  ros2 param set /gps_fault_injector horizontal.spike_enabled true
  ros2 param set /gps_fault_injector horizontal.spike_probability 0.1
  ros2 param set /gps_fault_injector horizontal.spike_magnitude 15.0

  # Sudden 20 m jump (RTK fix lost)
  ros2 param set /gps_fault_injector horizontal.jump_enabled true
  ros2 param set /gps_fault_injector horizontal.jump_magnitude 20.0

  # Restore clean operation
  ros2 param set /gps_fault_injector failure_mode none
"""

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import NavSatFix

from husky_sensor_sim.gps_fault_model import (
    GpsFaultModel, AXIS_NAMES, _M_PER_DEG_LAT, _m_per_deg_lon,
)
from husky_sensor_sim.seeding import apply_seed, seed_change_rejection

# Covariance index for diagonal element [i, i] in a flattened 3×3 row-major matrix
_DIAG = (0, 4, 8)


class GpsFaultInjectorNode(Node):

    def __init__(self) -> None:
        super().__init__('gps_fault_injector')

        # Seed before any subscription exists (see seeding.py).
        apply_seed(self)

        self.model = GpsFaultModel()
        self._last_stamp = None

        self._declare_params()
        self.add_on_set_parameters_callback(self._on_param_change)

        self._pub = self.create_publisher(NavSatFix, '/gps/fix_noisy', 10)
        self._sub = self.create_subscription(
            NavSatFix, '/gps/fix', self._gps_cb, 10)

        self.get_logger().info(
            'GpsFaultInjectorNode ready\n'
            '  Subscribing:  /gps/fix\n'
            '  Publishing:   /gps/fix_noisy\n'
            '  All faults OFF by default.\n'
            '  Example: ros2 param set /gps_fault_injector failure_mode dropout'
        )

    # ─── parameter declaration ────────────────────────────────────────────────

    def _declare_params(self) -> None:
        self.declare_parameter('enabled', True)
        self.declare_parameter('failure_mode', 'none')
        self.declare_parameter('intermittent_drop_prob', 0.0)

        for axis in AXIS_NAMES:
            self.declare_parameter(f'{axis}.noise_sigma', 0.0)
            self.declare_parameter(f'{axis}.bias',        0.0)
            self.declare_parameter(f'{axis}.drift_rate',  0.0)
            self.declare_parameter(f'{axis}.dead',        False)

        self.declare_parameter('horizontal.spike_enabled',     False)
        self.declare_parameter('horizontal.spike_magnitude',   10.0)
        self.declare_parameter('horizontal.spike_probability', 0.02)
        self.declare_parameter('horizontal.jump_enabled',      False)
        self.declare_parameter('horizontal.jump_magnitude',    20.0)
        self.declare_parameter('horizontal.jump_probability',  0.0)

    def _on_param_change(self, params) -> SetParametersResult:
        rejected = seed_change_rejection(self, params)
        if rejected is not None:
            return rejected

        for p in params:
            if '.' not in p.name:
                if   p.name == 'enabled':
                    self.model.enabled = bool(p.value)
                elif p.name == 'failure_mode':
                    self.model.failure_mode = str(p.value)
                elif p.name == 'intermittent_drop_prob':
                    self.model.intermittent_drop_prob = float(p.value)
            else:
                prefix, attr = p.name.split('.', 1)

                if prefix in self.model.axes:
                    axis = self.model.axes[prefix]
                    if   attr == 'noise_sigma': axis.noise_sigma = float(p.value)
                    elif attr == 'bias':        axis.bias        = float(p.value)
                    elif attr == 'drift_rate':  axis.drift_rate  = float(p.value)
                    elif attr == 'dead':        axis.dead        = bool(p.value)

                elif prefix == 'horizontal':
                    s = self.model.sensor
                    if   attr == 'spike_enabled':     s.spike_enabled     = bool(p.value)
                    elif attr == 'spike_magnitude':   s.spike_magnitude   = float(p.value)
                    elif attr == 'spike_probability': s.spike_probability = float(p.value)
                    elif attr == 'jump_enabled':      s.jump_enabled      = bool(p.value)
                    elif attr == 'jump_magnitude':    s.jump_magnitude    = float(p.value)
                    elif attr == 'jump_probability':  s.jump_probability  = float(p.value)

            self.get_logger().info(f'[gps_fault] {p.name} = {p.value!r}')

        return SetParametersResult(successful=True)

    # ─── GPS callback ─────────────────────────────────────────────────────────

    def _gps_cb(self, msg: NavSatFix) -> None:
        if not self.model.should_publish():
            return

        dt = self._compute_dt(msg.header.stamp)

        out = NavSatFix()
        out.header = msg.header
        out.status = msg.status

        lat, lon, alt = self.model.process_fix(
            msg.latitude, msg.longitude, msg.altitude, dt)
        out.latitude = lat
        out.longitude = lon
        out.altitude = alt

        self._fill_covariance(out, lat)
        self._pub.publish(out)

    # ─── helpers ──────────────────────────────────────────────────────────────

    def _compute_dt(self, stamp) -> float:
        if self._last_stamp is None:
            self._last_stamp = stamp
            return 0.1
        dt = (stamp.sec - self._last_stamp.sec) + \
             (stamp.nanosec - self._last_stamp.nanosec) * 1e-9
        self._last_stamp = stamp
        return dt if 0.0 < dt < 1.0 else 0.1

    def _fill_covariance(self, out: NavSatFix, latitude: float) -> None:
        """Populate the 3×3 position covariance (ENU: east, north, up) in m²."""
        sigma_lat = self.model.effective_sigma('latitude')   # metres (north)
        sigma_lon = self.model.effective_sigma('longitude')  # metres (east)
        sigma_alt = self.model.effective_sigma('altitude')   # metres (up)

        cov = [0.0] * 9
        cov[_DIAG[0]] = sigma_lon * sigma_lon   # east
        cov[_DIAG[1]] = sigma_lat * sigma_lat   # north
        cov[_DIAG[2]] = sigma_alt * sigma_alt   # up
        out.position_covariance = cov
        # 2 = COVARIANCE_TYPE_DIAGONAL_KNOWN
        out.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GpsFaultInjectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
