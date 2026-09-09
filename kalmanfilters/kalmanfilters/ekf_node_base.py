#!/usr/bin/env python3
"""
Base ROS node wrapping EkfCore. Subclasses declare which sensors they fuse.

Responsibilities:
  * declare/read every tunable parameter (mirrors robot_localization names)
  * run the predict step on a fixed-rate timer
  * feed each sensor callback into EkfCore.update()
  * publish nav_msgs/Odometry and the world_frame->odom (or ->base) TF
"""

import json

import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from std_msgs.msg import String
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

from .ekf_core import (EkfCore, STATE_DIM, X, Y, Z, ROLL, PITCH, YAW,
                       VX, VY, VZ, VROLL, VPITCH, VYAW)
from . import ros_helpers as rh

# Identity 15x15 default process noise (overridden by yaml in practice).
_DEFAULT_Q = (np.eye(STATE_DIM) * 0.05).flatten().tolist()
_DEFAULT_P0 = (np.eye(STATE_DIM) * 1e-3).flatten().tolist()


class EkfNodeBase(Node):
    def __init__(self, node_name):
        super().__init__(node_name)

        # --- core / timing params ---
        self.declare_parameter('frequency', 50.0)
        self.declare_parameter('sensor_timeout', 0.1)
        self.declare_parameter('two_d_mode', True)
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('publish_debug_topic', False)
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_link_frame', 'base_footprint')
        self.declare_parameter('world_frame', 'odom')
        self.declare_parameter('output_topic', 'odometry/filtered')

        # --- matrices ---
        self.declare_parameter('process_noise_covariance', _DEFAULT_Q)
        self.declare_parameter('initial_estimate_covariance', _DEFAULT_P0)

        # --- outlier gating (Mahalanobis / NIS), None disables ---
        self.declare_parameter('mahalanobis_threshold', 0.0)

        # --- covariance fallbacks when a message ships zeros ---
        self.declare_parameter('default_pose_cov', 1e-3)
        self.declare_parameter('default_twist_cov', 1e-3)
        self.declare_parameter('default_orient_cov', 1e-3)
        self.declare_parameter('default_avel_cov', 1e-3)
        self.declare_parameter('default_accel_cov', 1e-2)

        gp = self.get_parameter
        self.frequency = float(gp('frequency').value)
        self.sensor_timeout = float(gp('sensor_timeout').value)
        self.publish_tf = bool(gp('publish_tf').value)
        self.map_frame = gp('map_frame').value
        self.odom_frame = gp('odom_frame').value
        self.base_link_frame = gp('base_link_frame').value
        self.world_frame = gp('world_frame').value
        self.output_topic = gp('output_topic').value

        thresh = float(gp('mahalanobis_threshold').value)
        self.mahalanobis_threshold = thresh if thresh > 0.0 else None

        self.default_pose_cov = float(gp('default_pose_cov').value)
        self.default_twist_cov = float(gp('default_twist_cov').value)
        self.default_orient_cov = float(gp('default_orient_cov').value)
        self.default_avel_cov = float(gp('default_avel_cov').value)
        self.default_accel_cov = float(gp('default_accel_cov').value)

        self.ekf = EkfCore(
            process_noise_covariance=gp('process_noise_covariance').value,
            initial_estimate_covariance=gp('initial_estimate_covariance').value,
            two_d_mode=bool(gp('two_d_mode').value),
        )

        self._publish_debug = bool(gp('publish_debug_topic').value)
        self._debug_pub = (
            self.create_publisher(String, 'ekf_debug', 10)
            if self._publish_debug else None)

        self.pub = self.create_publisher(Odometry, self.output_topic, 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self._last_predict = None

        # Subclasses populate this with sensor configs before subscribing.
        self.configure_sensors()

        self.timer = self.create_timer(1.0 / self.frequency, self._on_timer)

    # ------------------------------------------------------------------ #
    # To be overridden by subclasses
    # ------------------------------------------------------------------ #
    def configure_sensors(self):
        raise NotImplementedError

    # ------------------------------------------------------------------ #
    # Subscription factories used by subclasses
    # ------------------------------------------------------------------ #
    def add_odom_source(self, topic, config, sensor_id, seed_on_first=False):
        cfg = list(config)

        def cb(msg):
            res = rh.measurement_from_odom(
                msg, cfg, self.default_pose_cov, self.default_twist_cov)
            if res is None:
                return
            z, H, R = res
            if not self.ekf.initialized and seed_on_first:
                self.ekf.seed(z, H)
                return
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.ekf.update(z, H, R, self.mahalanobis_threshold,
                             sensor_id=sensor_id, stamp=stamp)
            self._maybe_publish_debug()

        self.create_subscription(Odometry, topic, cb, 10)

    def add_imu_source(self, topic, config, sensor_id):
        cfg = list(config)

        def cb(msg):
            res = rh.measurement_from_imu(
                msg, cfg, self.default_orient_cov, self.default_avel_cov,
                self.default_accel_cov)
            if res is None:
                return
            z, H, R = res
            if not self.ekf.initialized:
                # Orientation seeds yaw so the very first predict is sane.
                self.ekf.seed(z, H)
                return
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.ekf.update(z, H, R, self.mahalanobis_threshold,
                             sensor_id=sensor_id, stamp=stamp)
            self._maybe_publish_debug()

        self.create_subscription(Imu, topic, cb, 10)

    def _maybe_publish_debug(self):
        """Publish the most recent EkfUpdateRecord as JSON on 'ekf_debug',
        for live `ros2 topic echo` sanity-checking only. Off by default
        (publish_debug_topic:=false); no consumer in this repo depends on it —
        the CSV exporter re-runs the EKF offline and reads last_update
        in-process instead."""
        if not self._publish_debug or self.ekf.last_update is None:
            return
        r = self.ekf.last_update
        payload = {
            'sensor_id': r.sensor_id,
            'stamp': r.stamp,
            'z': r.z.tolist(),
            'nu': r.nu.tolist(),
            'S': r.S.tolist(),
            'nis': r.nis,
            'applied': r.applied,
        }
        msg = String()
        msg.data = json.dumps(payload)
        self._debug_pub.publish(msg)

    # ------------------------------------------------------------------ #
    # Timer: predict + publish
    # ------------------------------------------------------------------ #
    def _on_timer(self):
        now = self.get_clock().now()
        if self._last_predict is not None and self.ekf.initialized:
            dt = (now - self._last_predict).nanoseconds * 1e-9
            self.ekf.predict(dt)
        self._last_predict = now

        if self.ekf.initialized:
            self._publish(now)

    def _publish(self, now):
        x = self.ekf.x
        msg = Odometry()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = self.world_frame
        msg.child_frame_id = self.base_link_frame
        msg.pose.pose.position.x = x[X]
        msg.pose.pose.position.y = x[Y]
        msg.pose.pose.position.z = x[Z]
        qx, qy, qz, qw = rh.euler_to_quat(x[ROLL], x[PITCH], x[YAW])
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        msg.twist.twist.linear.x = x[VX]
        msg.twist.twist.linear.y = x[VY]
        msg.twist.twist.angular.z = x[VYAW]

        # Map 15x15 P into the 6x6 pose/twist covariance blocks.
        pose_idx = [X, Y, Z, ROLL, PITCH, YAW]
        twist_idx = [VX, VY, VZ, VROLL, VPITCH, VYAW]
        pcov = np.zeros((6, 6))
        tcov = np.zeros((6, 6))
        for i in range(6):
            for j in range(6):
                pcov[i, j] = self.ekf.P[pose_idx[i], pose_idx[j]]
                tcov[i, j] = self.ekf.P[twist_idx[i], twist_idx[j]]
        msg.pose.covariance = pcov.flatten().tolist()
        msg.twist.covariance = tcov.flatten().tolist()
        self.pub.publish(msg)

        if self.publish_tf:
            self._publish_tf(now, x)

    def _publish_tf(self, now, x):
        t = TransformStamped()
        t.header.stamp = now.to_msg()
        if self.world_frame == self.map_frame:
            # Global filter owns map->odom. We publish map->base here and let
            # the local filter own odom->base; to avoid a TF tree conflict the
            # global node overrides this method. Default: world->base.
            t.header.frame_id = self.world_frame
            t.child_frame_id = self.base_link_frame
        else:
            t.header.frame_id = self.world_frame
            t.child_frame_id = self.base_link_frame
        t.transform.translation.x = x[X]
        t.transform.translation.y = x[Y]
        t.transform.translation.z = x[Z]
        qx, qy, qz, qw = rh.euler_to_quat(x[ROLL], x[PITCH], x[YAW])
        t.transform.rotation.x = qx
        t.transform.rotation.y = qy
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self.tf_broadcaster.sendTransform(t)
