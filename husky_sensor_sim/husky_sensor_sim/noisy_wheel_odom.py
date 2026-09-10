#!/usr/bin/env python3
"""
Noisy wheel odometry node for Husky fault-injection experiments.

Reads all four wheel joint velocities from /joint_states, applies
per-encoder fault models (noise, bias, scale, spikes, dropout, stuck),
then derives differential-drive odometry and publishes to /wheel/odom_noisy.

All fault parameters are live-adjustable via ros2 param set — no restart needed.

Wheel physical constants (from husky.urdf.xacro):
  wheel_radius = 0.1651 m
  track        = 0.555  m  (lateral wheel separation)

Usage examples:
  # Kill the rear-left encoder entirely
  ros2 param set /noisy_wheel_odom rear_left.failure_mode dropout

  # Add Gaussian noise to both right wheels (e.g. dirty bearings)
  ros2 param set /noisy_wheel_odom front_right.noise_sigma 0.3
  ros2 param set /noisy_wheel_odom rear_right.noise_sigma 0.3

  # Simulate a 5 % scale calibration error on front-left
  ros2 param set /noisy_wheel_odom front_left.scale 1.05

  # Freeze rear-right at its current reading
  ros2 param set /noisy_wheel_odom rear_right.failure_mode stuck

  # Re-enable a previously killed encoder
  ros2 param set /noisy_wheel_odom rear_left.failure_mode none
"""

import math

import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry

from husky_sensor_sim.encoder_model import EncoderFaultModel
from husky_sensor_sim.seeding import apply_seed, seed_change_rejection


# ── Husky physical constants ──────────────────────────────────────────────────
WHEEL_RADIUS = 0.1651   # metres
TRACK        = 0.555    # metres (lateral separation between left and right wheels)

ENCODER_NAMES = ('front_left', 'front_right', 'rear_left', 'rear_right')

JOINT_TO_ENCODER = {
    'front_left_wheel':  'front_left',
    'front_right_wheel': 'front_right',
    'rear_left_wheel':   'rear_left',
    'rear_right_wheel':  'rear_right',
}


class NoisyWheelOdomNode(Node):

    def __init__(self) -> None:
        super().__init__('noisy_wheel_odom')

        # Seed before any subscription exists, so no callback can consume
        # randomness ahead of it (see seeding.py).
        apply_seed(self)

        # One fault model per encoder
        self.encoders: dict[str, EncoderFaultModel] = {
            name: EncoderFaultModel(name) for name in ENCODER_NAMES
        }

        self._declare_encoder_params()
        self.add_on_set_parameters_callback(self._on_param_change)

        # Odometry integration state
        self._x:     float = 0.0
        self._y:     float = 0.0
        self._theta: float = 0.0
        self._last_stamp = None

        # Joint name → index map, built from the first JointState message
        self._joint_idx: dict[str, int] = {}

        self._pub = self.create_publisher(Odometry, '/wheel/odom_noisy', 10)
        self._sub = self.create_subscription(
            JointState, '/joint_states', self._joint_cb, 10)

        self.get_logger().info(
            'NoisyWheelOdomNode ready — publishing /wheel/odom_noisy\n'
            '  All encoder faults OFF by default.\n'
            '  Example: ros2 param set /noisy_wheel_odom rear_left.failure_mode dropout'
        )

    # ─── parameter declaration ────────────────────────────────────────────────

    def _declare_encoder_params(self) -> None:
        for name in ENCODER_NAMES:
            self.declare_parameter(f'{name}.enabled',           True)
            self.declare_parameter(f'{name}.noise_sigma',       0.0)
            self.declare_parameter(f'{name}.bias',              0.0)
            self.declare_parameter(f'{name}.scale',             1.0)
            self.declare_parameter(f'{name}.spike_enabled',     False)
            self.declare_parameter(f'{name}.spike_magnitude',   5.0)
            self.declare_parameter(f'{name}.spike_probability', 0.05)
            self.declare_parameter(f'{name}.failure_mode',      'none')

    def _on_param_change(self, params) -> SetParametersResult:
        rejected = seed_change_rejection(self, params)
        if rejected is not None:
            return rejected

        for p in params:
            parts = p.name.split('.', 1)
            if len(parts) != 2:
                continue
            enc_name, attr = parts
            if enc_name not in self.encoders:
                continue
            enc = self.encoders[enc_name]

            if   attr == 'enabled':           enc.enabled           = bool(p.value)
            elif attr == 'noise_sigma':        enc.noise_sigma        = float(p.value)
            elif attr == 'bias':               enc.bias               = float(p.value)
            elif attr == 'scale':              enc.scale              = float(p.value)
            elif attr == 'spike_enabled':      enc.spike_enabled      = bool(p.value)
            elif attr == 'spike_magnitude':    enc.spike_magnitude    = float(p.value)
            elif attr == 'spike_probability':  enc.spike_probability  = float(p.value)
            elif attr == 'failure_mode':
                new_mode = str(p.value)
                # Capture the last good reading before freezing
                if new_mode == 'stuck' and enc.failure_mode != 'stuck':
                    enc.capture_stuck_value()
                enc.failure_mode = new_mode

            self.get_logger().info(f'[encoder:{enc_name}] {attr} = {p.value!r}')

        return SetParametersResult(successful=True)

    # ─── joint state callback ─────────────────────────────────────────────────

    def _joint_cb(self, msg: JointState) -> None:
        # Build the joint-name → index map on the first message
        if not self._joint_idx:
            self._joint_idx = {name: i for i, name in enumerate(msg.name)}

        stamp = msg.header.stamp

        if self._last_stamp is None:
            self._last_stamp = stamp
            return

        dt = (stamp.sec - self._last_stamp.sec) + \
             (stamp.nanosec - self._last_stamp.nanosec) * 1e-9
        self._last_stamp = stamp

        if dt <= 0.0 or dt > 0.5:
            return

        # ── read raw angular velocities ──────────────────────────────────────
        def raw_omega(joint: str) -> float:
            idx = self._joint_idx.get(joint)
            if idx is None or idx >= len(msg.velocity):
                return 0.0
            return float(msg.velocity[idx])

        raw = {
            'front_left':  raw_omega('front_left_wheel'),
            'front_right': raw_omega('front_right_wheel'),
            'rear_left':   raw_omega('rear_left_wheel'),
            'rear_right':  raw_omega('rear_right_wheel'),
        }

        # ── apply per-encoder fault models ───────────────────────────────────
        faulted = {name: self.encoders[name].process(raw[name])
                   for name in ENCODER_NAMES}

        # ── 4-wheel differential-drive kinematics ────────────────────────────
        # Average the two wheels on each side, then convert to linear velocity.
        v_left  = (faulted['front_left']  + faulted['rear_left'])  * 0.5 * WHEEL_RADIUS
        v_right = (faulted['front_right'] + faulted['rear_right']) * 0.5 * WHEEL_RADIUS

        v         = (v_right + v_left)  * 0.5
        omega_yaw = (v_right - v_left)  / TRACK

        # ── 2nd-order Runge-Kutta (mid-point) pose integration ───────────────
        half_dtheta  = omega_yaw * dt * 0.5
        self._x     += v * math.cos(self._theta + half_dtheta) * dt
        self._y     += v * math.sin(self._theta + half_dtheta) * dt
        self._theta += omega_yaw * dt
        # Wrap theta to [-π, π]
        self._theta = math.atan2(math.sin(self._theta), math.cos(self._theta))

        self._publish(stamp, v, omega_yaw)

    # ─── publish ──────────────────────────────────────────────────────────────

    def _publish(self, stamp, vx: float, vyaw: float) -> None:
        odom = Odometry()
        odom.header.stamp    = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id  = 'base_footprint'

        odom.pose.pose.position.x = self._x
        odom.pose.pose.position.y = self._y
        odom.pose.pose.position.z = 0.0

        half = self._theta * 0.5
        odom.pose.pose.orientation.z = math.sin(half)
        odom.pose.pose.orientation.w = math.cos(half)
        # x and y quaternion components are 0 for a pure yaw rotation
        odom.pose.pose.orientation.x = 0.0
        odom.pose.pose.orientation.y = 0.0

        odom.twist.twist.linear.x  = vx
        odom.twist.twist.angular.z = vyaw

        # Propagate encoder noise through kinematics to get a meaningful covariance.
        # The EKF uses this to down-weight the measurement when encoders are noisy.
        cov_vx, cov_vyaw = self._compute_twist_covariance()
        odom.twist.covariance[0]  = cov_vx    # σ²(vx)
        odom.twist.covariance[35] = cov_vyaw  # σ²(ωz)

        # Pose covariance — modest diagonal; it will grow with integrated error
        odom.pose.covariance[0]  = 0.01
        odom.pose.covariance[7]  = 0.01
        odom.pose.covariance[35] = 0.01

        self._pub.publish(odom)

    def _compute_twist_covariance(self) -> tuple[float, float]:
        """
        Propagate per-encoder noise sigmas through differential-drive kinematics.

        Returns (var_vx, var_vyaw) — variances of forward velocity and yaw rate.
        A failed encoder contributes a large sigma (20 rad/s) to reflect that
        the EKF should distrust this measurement entirely.
        """
        R = WHEEL_RADIUS
        T = TRACK

        s_fl = self.encoders['front_left'].effective_noise_sigma()
        s_fr = self.encoders['front_right'].effective_noise_sigma()
        s_rl = self.encoders['rear_left'].effective_noise_sigma()
        s_rr = self.encoders['rear_right'].effective_noise_sigma()

        # v_left  = (ω_fl + ω_rl) / 2 * R  →  σ_vl = √(s_fl² + s_rl²) / 2 * R
        sigma_vl = math.sqrt(s_fl**2 + s_rl**2) * 0.5 * R
        sigma_vr = math.sqrt(s_fr**2 + s_rr**2) * 0.5 * R

        # v = (vl + vr) / 2  →  σ_v = √(σ_vl² + σ_vr²) / 2
        sigma_v     = math.sqrt(sigma_vl**2 + sigma_vr**2) * 0.5
        sigma_omega = math.sqrt(sigma_vl**2 + sigma_vr**2) / T

        MIN_VAR = 0.001
        return max(MIN_VAR, sigma_v**2), max(MIN_VAR, sigma_omega**2)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NoisyWheelOdomNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
