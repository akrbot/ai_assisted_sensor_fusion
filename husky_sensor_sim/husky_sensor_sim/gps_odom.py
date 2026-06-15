#!/usr/bin/env python3
"""
GPS → local XY odometry converter for Husky.

Converts a NavSatFix stream into a nav_msgs/Odometry with an absolute X-Y
position in a local ENU tangent plane, suitable for fusing directly as a
position source in a global EKF (no navsat_transform_node required).

The first valid fix is latched as the local origin, so the projected position
starts at (0, 0) — matching the robot's Gazebo spawn point and the odom frame.
A simple equirectangular (flat-earth) projection is used, which is accurate to
well under a centimetre over the hundreds-of-metres ranges of this simulation.

Only position is published; orientation and twist are left zero with large
covariances so the EKF takes only X-Y from this source.

Params:
  ~fix_topic       (default: /gps/fix)            input NavSatFix
  ~odom_topic      (default: /odometry/gps)       output Odometry
  ~frame_id        (default: map)                 odometry frame
  ~child_frame_id  (default: base_footprint)
  ~default_xy_cov  (default: 4.0)  fallback X-Y variance (m²) if fix has none
"""

import math

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix

_M_PER_DEG_LAT = 111_320.0


class GpsOdomNode(Node):
    def __init__(self) -> None:
        super().__init__('gps_odom')

        self.declare_parameter('fix_topic', '/gps/fix')
        self.declare_parameter('odom_topic', '/odometry/gps')
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('child_frame_id', 'base_footprint')
        self.declare_parameter('default_xy_cov', 4.0)

        fix_topic = self.get_parameter('fix_topic').value
        odom_topic = self.get_parameter('odom_topic').value
        self.frame_id = self.get_parameter('frame_id').value
        self.child_frame_id = self.get_parameter('child_frame_id').value
        self.default_xy_cov = float(self.get_parameter('default_xy_cov').value)

        self._origin = None  # (lat0, lon0, alt0, m_per_deg_lon)

        self._pub = self.create_publisher(Odometry, odom_topic, 10)
        self._sub = self.create_subscription(
            NavSatFix, fix_topic, self._fix_cb, 10)

        self.get_logger().info(
            f"gps_odom: '{fix_topic}' (NavSatFix) → '{odom_topic}' (Odometry), "
            f"frame '{self.frame_id}'"
        )

    def _fix_cb(self, msg: NavSatFix) -> None:
        if math.isnan(msg.latitude) or math.isnan(msg.longitude):
            return

        if self._origin is None:
            m_per_deg_lon = _M_PER_DEG_LAT * max(
                math.cos(math.radians(msg.latitude)), 1e-6)
            self._origin = (msg.latitude, msg.longitude, msg.altitude, m_per_deg_lon)
            self.get_logger().info(
                f"gps_odom origin latched: lat={msg.latitude:.8f}, "
                f"lon={msg.longitude:.8f}")

        lat0, lon0, alt0, m_per_deg_lon = self._origin
        east = (msg.longitude - lon0) * m_per_deg_lon
        north = (msg.latitude - lat0) * _M_PER_DEG_LAT

        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.frame_id
        out.child_frame_id = self.child_frame_id
        out.pose.pose.position.x = east
        out.pose.pose.position.y = north
        out.pose.pose.position.z = 0.0
        out.pose.pose.orientation.w = 1.0

        # Pose covariance: take X-Y from the fix's east/north variance when known.
        cov = [0.0] * 36
        if msg.position_covariance_type != NavSatFix.COVARIANCE_TYPE_UNKNOWN:
            cov[0] = max(msg.position_covariance[0], 1e-4)   # east  → x
            cov[7] = max(msg.position_covariance[4], 1e-4)   # north → y
        else:
            cov[0] = self.default_xy_cov
            cov[7] = self.default_xy_cov
        cov[14] = 1e6   # z   — unused
        cov[21] = 1e6   # roll
        cov[28] = 1e6   # pitch
        cov[35] = 1e6   # yaw
        out.pose.covariance = cov

        self._pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GpsOdomNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
