#!/usr/bin/env python3
"""
IMU fault injection node for Husky sensor simulation.

Subscribes to an incoming IMU topic, applies configurable per-axis and
per-sensor fault models, then republishes to a separate noisy topic.

All fault parameters are live-adjustable via ros2 param set — no restart needed.

Fault modes (set via the 'failure_mode' parameter):
  none         — continuous distortions only (noise, bias, scale, drift, spikes)
  dropout      — sensor goes silent (cable disconnected, power failure)
  stuck        — repeats the last received reading (UART timeout, firmware hang)
  intermittent — random message drops (set intermittent_drop_prob, e.g. 0.3 = 30%)

Per-axis faults (gyro_x/y/z, accel_x/y/z):
  noise_sigma  — Gaussian noise std-dev (rad/s for gyro, m/s² for accel)
  bias         — constant additive offset
  scale        — multiplicative gain error (1.0 = perfect)
  drift_rate   — bias accumulation rate per second (simulates temperature drift)
  dead         — forces axis to 0 permanently (open ADC channel)

Per-sensor faults (gyro / accel):
  spike_enabled / spike_magnitude / spike_probability
  saturation_enabled / saturation_limit

Quick examples:
  # Kill the entire IMU (cable pull)
  ros2 param set /imu_fault_injector failure_mode dropout

  # Freeze output (firmware hang)
  ros2 param set /imu_fault_injector failure_mode stuck

  # Heavy gyro Z noise (vibration affecting yaw rate)
  ros2 param set /imu_fault_injector gyro_z.noise_sigma 0.15

  # Gyro bias causing heading drift at 1 deg/s
  ros2 param set /imu_fault_injector gyro_z.bias 0.01745

  # Slow gyro bias drift (temperature ramp) at 0.001 rad/s per second
  ros2 param set /imu_fault_injector gyro_z.drift_rate 0.001

  # Kill the Z gyro axis only (common single-axis MEMS failure)
  ros2 param set /imu_fault_injector gyro_z.dead true

  # Enable accelerometer spikes (shock / vibration glitches)
  ros2 param set /imu_fault_injector accel.spike_enabled true
  ros2 param set /imu_fault_injector accel.spike_probability 0.05
  ros2 param set /imu_fault_injector accel.spike_magnitude 9.8

  # Simulate flaky USB: drop 20% of messages
  ros2 param set /imu_fault_injector failure_mode intermittent
  ros2 param set /imu_fault_injector intermittent_drop_prob 0.2

  # Restore clean operation
  ros2 param set /imu_fault_injector failure_mode none
"""

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import Imu

from husky_sensor_sim.imu_fault_model import ImuFaultModel, AXIS_NAMES, SENSOR_NAMES
from husky_sensor_sim.seeding import apply_seed, seed_change_rejection

# Covariance index for diagonal element [i, i] in a flattened 3×3 row-major matrix
_DIAG = (0, 4, 8)

_GYRO_DEFAULT_SPIKE_MAG = 2.0    # rad/s — typical glitch on MEMS gyro
_ACCEL_DEFAULT_SPIKE_MAG = 5.0   # m/s²
_GYRO_DEFAULT_SAT_LIMIT = 34.9   # rad/s (~±2000 deg/s, ICM-42688 full range)
_ACCEL_DEFAULT_SAT_LIMIT = 156.9 # m/s² (~±16 g)

# Sensor-level parameter defaults keyed by sensor name
_SENSOR_DEFAULTS = {
    'gyro':  {'spike_magnitude': _GYRO_DEFAULT_SPIKE_MAG,
               'saturation_limit': _GYRO_DEFAULT_SAT_LIMIT},
    'accel': {'spike_magnitude': _ACCEL_DEFAULT_SPIKE_MAG,
               'saturation_limit': _ACCEL_DEFAULT_SAT_LIMIT},
}


class ImuFaultInjectorNode(Node):

    def __init__(self) -> None:
        super().__init__('imu_fault_injector')

        # Seed before any subscription exists (see seeding.py).
        apply_seed(self)

        self.model = ImuFaultModel()
        self._last_stamp = None

        self._declare_params()
        self.add_on_set_parameters_callback(self._on_param_change)

        self._pub = self.create_publisher(Imu, '/imu/data_noisy', 10)
        self._sub = self.create_subscription(
            Imu, '/imu/data', self._imu_cb, 10)

        self.get_logger().info(
            'ImuFaultInjectorNode ready\n'
            '  Subscribing:  /imu/data\n'
            '  Publishing:   /imu/data_noisy\n'
            '  All faults OFF by default.\n'
            '  Example: ros2 param set /imu_fault_injector failure_mode dropout'
        )

    # ─── parameter declaration ────────────────────────────────────────────────

    def _declare_params(self) -> None:
        self.declare_parameter('enabled', True)
        self.declare_parameter('failure_mode', 'none')
        self.declare_parameter('intermittent_drop_prob', 0.0)

        for axis in AXIS_NAMES:
            self.declare_parameter(f'{axis}.noise_sigma', 0.0)
            self.declare_parameter(f'{axis}.bias',        0.0)
            self.declare_parameter(f'{axis}.scale',       1.0)
            self.declare_parameter(f'{axis}.drift_rate',  0.0)
            self.declare_parameter(f'{axis}.dead',        False)

        for sensor in SENSOR_NAMES:
            self.declare_parameter(f'{sensor}.spike_enabled',     False)
            self.declare_parameter(f'{sensor}.spike_magnitude',
                                   _SENSOR_DEFAULTS[sensor]['spike_magnitude'])
            self.declare_parameter(f'{sensor}.spike_probability',  0.02)
            self.declare_parameter(f'{sensor}.saturation_enabled', False)
            self.declare_parameter(f'{sensor}.saturation_limit',
                                   _SENSOR_DEFAULTS[sensor]['saturation_limit'])

    def _on_param_change(self, params) -> SetParametersResult:
        rejected = seed_change_rejection(self, params)
        if rejected is not None:
            return rejected

        for p in params:
            if '.' not in p.name:
                # Global parameters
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
                    if   attr == 'noise_sigma': axis.noise_sigma  = float(p.value)
                    elif attr == 'bias':        axis.bias         = float(p.value)
                    elif attr == 'scale':       axis.scale        = float(p.value)
                    elif attr == 'drift_rate':  axis.drift_rate   = float(p.value)
                    elif attr == 'dead':        axis.dead         = bool(p.value)

                elif prefix in self.model.sensors:
                    s = self.model.sensors[prefix]
                    if   attr == 'spike_enabled':     s.spike_enabled     = bool(p.value)
                    elif attr == 'spike_magnitude':   s.spike_magnitude   = float(p.value)
                    elif attr == 'spike_probability': s.spike_probability = float(p.value)
                    elif attr == 'saturation_enabled':s.saturation_enabled= bool(p.value)
                    elif attr == 'saturation_limit':  s.saturation_limit  = float(p.value)

            self.get_logger().info(f'[imu_fault] {p.name} = {p.value!r}')

        return SetParametersResult(successful=True)

    # ─── IMU callback ─────────────────────────────────────────────────────────

    def _imu_cb(self, msg: Imu) -> None:
        if not self.model.should_publish():
            return

        stamp = msg.header.stamp
        dt = self._compute_dt(stamp)

        out = Imu()
        out.header = msg.header

        # Orientation passes through: the IMU internal AHRS still provides it.
        # In stuck/failed mode the orientation covariance is inflated to signal
        # that the EKF should not trust this measurement.
        out.orientation = msg.orientation

        # Apply gyro faults
        gx, gy, gz = self.model.process_gyro(
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z,
            dt,
        )
        out.angular_velocity.x = gx
        out.angular_velocity.y = gy
        out.angular_velocity.z = gz

        # Apply accel faults
        ax, ay, az = self.model.process_accel(
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
            dt,
        )
        out.linear_acceleration.x = ax
        out.linear_acceleration.y = ay
        out.linear_acceleration.z = az

        self._fill_covariances(out, msg.orientation_covariance)
        self._pub.publish(out)

    # ─── helpers ──────────────────────────────────────────────────────────────

    def _compute_dt(self, stamp) -> float:
        if self._last_stamp is None:
            self._last_stamp = stamp
            return 0.01
        dt = (stamp.sec - self._last_stamp.sec) + \
             (stamp.nanosec - self._last_stamp.nanosec) * 1e-9
        self._last_stamp = stamp
        return dt if 0.0 < dt < 1.0 else 0.01

    def _fill_covariances(self, out: Imu, incoming_orient_cov) -> None:
        """Populate angular_velocity and linear_acceleration covariances."""
        gyro_cov  = [0.0] * 9
        accel_cov = [0.0] * 9
        for i, axis in enumerate('xyz'):
            sg = self.model.effective_gyro_sigma(axis)
            sa = self.model.effective_accel_sigma(axis)
            gyro_cov[_DIAG[i]]  = sg * sg
            accel_cov[_DIAG[i]] = sa * sa

        out.angular_velocity_covariance    = gyro_cov
        out.linear_acceleration_covariance = accel_cov

        # Orientation covariance: pass through from source, or mark invalid on failure
        if not self.model.enabled or self.failure_mode_is_hard_failure():
            out.orientation_covariance = [-1.0] + [0.0] * 8
        else:
            out.orientation_covariance = list(incoming_orient_cov)

    def failure_mode_is_hard_failure(self) -> bool:
        return self.model.failure_mode in ('dropout', 'stuck')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ImuFaultInjectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
