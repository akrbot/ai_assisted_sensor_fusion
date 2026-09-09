#!/usr/bin/env python3
"""
Global (map-frame) EKF: fuses wheel odometry + IMU + GPS position.

GPS bounds the long-term drift the local filter accumulates. Owns the
map->odom TF (REP-105): the filter estimates map->base_footprint internally,
then publishes map->odom = (map->base) * (odom->base)^-1 using the local
filter's odom->base transform from TF.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from tf2_ros import Buffer, TransformListener

from .ekf_node_base import EkfNodeBase
from . import ros_helpers as rh
from .ekf_core import X, Y, Z, ROLL, PITCH, YAW


def _mat_from_xyz_rpy(x, y, z, roll, pitch, yaw):
    qx, qy, qz, qw = rh.euler_to_quat(roll, pitch, yaw)
    return _mat_from_quat_trans(qx, qy, qz, qw, x, y, z)


def _mat_from_quat_trans(qx, qy, qz, qw, x, y, z):
    n = qx * qx + qy * qy + qz * qz + qw * qw
    s = 0.0 if n == 0.0 else 2.0 / n
    wx, wy, wz = s * qw * qx, s * qw * qy, s * qw * qz
    xx, xy, xz = s * qx * qx, s * qx * qy, s * qx * qz
    yy, yz, zz = s * qy * qy, s * qy * qz, s * qz * qz
    M = np.eye(4)
    M[0, 0] = 1.0 - (yy + zz)
    M[0, 1] = xy - wz
    M[0, 2] = xz + wy
    M[1, 0] = xy + wz
    M[1, 1] = 1.0 - (xx + zz)
    M[1, 2] = yz - wx
    M[2, 0] = xz - wy
    M[2, 1] = yz + wx
    M[2, 2] = 1.0 - (xx + yy)
    M[0, 3], M[1, 3], M[2, 3] = x, y, z
    return M


class EkfGlobalNode(EkfNodeBase):
    def __init__(self):
        super().__init__('ekf_global')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

    def configure_sensors(self):
        self.declare_parameter('odom0', '/wheel/odom_noisy')
        self.declare_parameter('odom0_config', [
            False, False, False, False, False, False,
            True, False, False, False, False, True,
            False, False, False])
        self.declare_parameter('imu0', '/imu/data_noisy')
        self.declare_parameter('imu0_config', [
            False, False, False, False, False, True,
            False, False, False, False, False, True,
            False, False, False])
        self.declare_parameter('odom1', '/odometry/gps_noisy')
        self.declare_parameter('odom1_config', [
            True, True, False, False, False, False,
            False, False, False, False, False, False,
            False, False, False])

        self.add_odom_source(
            self.get_parameter('odom0').value,
            self.get_parameter('odom0_config').value,
            sensor_id='odom0')
        self.add_imu_source(
            self.get_parameter('imu0').value,
            self.get_parameter('imu0_config').value,
            sensor_id='imu0')
        # GPS is the absolute source — seed the filter origin from the first fix.
        self.add_odom_source(
            self.get_parameter('odom1').value,
            self.get_parameter('odom1_config').value,
            sensor_id='odom1', seed_on_first=True)

    def _publish_tf(self, now, x):
        """Publish map->odom = (map->base) * (odom->base)^-1."""
        map_base = _mat_from_xyz_rpy(
            x[X], x[Y], x[Z], x[ROLL], x[PITCH], x[YAW])
        try:
            tf = self.tf_buffer.lookup_transform(
                self.odom_frame, self.base_link_frame,
                rclpy.time.Time())
        except Exception:
            return  # odom->base not available yet; skip this cycle
        tr = tf.transform.translation
        ro = tf.transform.rotation
        odom_base = _mat_from_quat_trans(
            ro.x, ro.y, ro.z, ro.w, tr.x, tr.y, tr.z)
        map_odom = map_base @ np.linalg.inv(odom_base)

        t = TransformStamped()
        t.header.stamp = now.to_msg()
        t.header.frame_id = self.map_frame
        t.child_frame_id = self.odom_frame
        t.transform.translation.x = map_odom[0, 3]
        t.transform.translation.y = map_odom[1, 3]
        t.transform.translation.z = map_odom[2, 3]
        qx, qy, qz, qw = _quat_from_mat(map_odom)
        t.transform.rotation.x = qx
        t.transform.rotation.y = qy
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self.tf_broadcaster.sendTransform(t)


def _quat_from_mat(M):
    tr = M[0, 0] + M[1, 1] + M[2, 2]
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        qw = 0.25 / s
        qx = (M[2, 1] - M[1, 2]) * s
        qy = (M[0, 2] - M[2, 0]) * s
        qz = (M[1, 0] - M[0, 1]) * s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = 2.0 * np.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2])
        qw = (M[2, 1] - M[1, 2]) / s
        qx = 0.25 * s
        qy = (M[0, 1] + M[1, 0]) / s
        qz = (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = 2.0 * np.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2])
        qw = (M[0, 2] - M[2, 0]) / s
        qx = (M[0, 1] + M[1, 0]) / s
        qy = 0.25 * s
        qz = (M[1, 2] + M[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1])
        qw = (M[1, 0] - M[0, 1]) / s
        qx = (M[0, 2] + M[2, 0]) / s
        qy = (M[1, 2] + M[2, 1]) / s
        qz = 0.25 * s
    return qx, qy, qz, qw


def main(args=None):
    rclpy.init(args=args)
    node = EkfGlobalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
