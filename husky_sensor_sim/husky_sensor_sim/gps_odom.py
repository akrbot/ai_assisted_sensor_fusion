#!/usr/bin/env python3
"""
GPS → map-frame XY odometry converter for Husky.

Converts a NavSatFix stream into a nav_msgs/Odometry with an absolute X-Y
position, suitable for fusing directly as a position source in a global EKF
(no navsat_transform_node required).

Frame alignment (the part that matters):
------------------------------------------
The raw GPS projection lives in an ENU tangent plane: +x = East, +y = North.
The robot's map/odom frame, however, is body-aligned at spawn — its +x points
along the robot's *initial heading*, which is NOT generally East. In this sim
the husky spawns facing roughly West, so ENU and the map frame are rotated by
~180°. Feeding raw east/north straight into the global EKF then makes GPS fight
the wheel+IMU estimate (GPS pulls one way, dead-reckoning the other) and the
filter diverges.

To fix this we replicate what robot_localization's navsat_transform_node does
internally: at the moment the GPS origin is latched we also capture
  * the robot's absolute heading in the ENU frame (from the IMU, which is
    world/ENU-referenced — `initial_orientation_as_reference:=false`), and
  * the robot's heading and position in the map frame (from a reference
    odometry source, e.g. the local EKF).
The difference gives the ENU→map yaw, and every projected fix is rotated by it
so the published position is consistent with the map frame the EKF lives in.

A simple equirectangular (flat-earth) projection is used, which is accurate to
well under a centimetre over the hundreds-of-metres ranges of this simulation.

Only position is published; orientation and twist are left zero with large
covariances so the EKF takes only X-Y from this source.

Params:
  ~fix_topic       (default: /gps/fix)            input NavSatFix
  ~odom_topic      (default: /odometry/gps)       output Odometry
  ~frame_id        (default: map)                 odometry frame
  ~child_frame_id  (default: base_footprint)
  ~imu_topic       (default: /imu/data)           absolute (ENU) heading source
  ~ref_odom_topic  (default: /wheel/odom)         map-frame pose reference
  ~yaw_offset      (default: NaN)  manual ENU→map yaw (rad). When finite this
                                   overrides the automatic IMU/odom alignment.
  ~default_xy_cov  (default: 4.0)  fallback X-Y variance (m²) if fix has none
  ~xy_cov_scale    (default: 1.0)  multiplier applied to the published X-Y
                                   covariance. Raise it (>1) to make a global
                                   EKF trust GPS less and produce a smoother,
                                   less jumpy estimate; the raw fix is unchanged.
"""

import math

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix

_M_PER_DEG_LAT = 111_320.0


def _yaw_from_quat(q) -> float:
    """Planar yaw from a geometry_msgs Quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class GpsOdomNode(Node):
    def __init__(self) -> None:
        super().__init__('gps_odom')

        self.declare_parameter('fix_topic', '/gps/fix')
        self.declare_parameter('odom_topic', '/odometry/gps')
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('child_frame_id', 'base_footprint')
        self.declare_parameter('imu_topic', '/imu/data')
        self.declare_parameter('ref_odom_topic', '/wheel/odom')
        self.declare_parameter('yaw_offset', float('nan'))
        self.declare_parameter('default_xy_cov', 4.0)
        self.declare_parameter('xy_cov_scale', 1.0)

        fix_topic = self.get_parameter('fix_topic').value
        odom_topic = self.get_parameter('odom_topic').value
        self.frame_id = self.get_parameter('frame_id').value
        self.child_frame_id = self.get_parameter('child_frame_id').value
        imu_topic = self.get_parameter('imu_topic').value
        ref_odom_topic = self.get_parameter('ref_odom_topic').value
        self.manual_yaw_offset = float(self.get_parameter('yaw_offset').value)
        self.default_xy_cov = float(self.get_parameter('default_xy_cov').value)
        self.xy_cov_scale = float(self.get_parameter('xy_cov_scale').value)

        self._origin = None        # (lat0, lon0, alt0, m_per_deg_lon)
        self._yaw_offset = None    # ENU→map rotation, latched once
        self._map_origin = (0.0, 0.0)  # robot map position when origin latched

        # Latest absolute (ENU) heading and map-frame pose, for alignment.
        self._imu_yaw = None
        self._ref_yaw = None
        self._ref_xy = None

        self._pub = self.create_publisher(Odometry, odom_topic, 10)
        self._sub = self.create_subscription(
            NavSatFix, fix_topic, self._fix_cb, 10)

        # Heading sources are only needed for automatic alignment.
        if math.isnan(self.manual_yaw_offset):
            from sensor_msgs.msg import Imu  # local import keeps deps obvious
            self._imu_sub = self.create_subscription(
                Imu, imu_topic, self._imu_cb, 10)
            self._ref_sub = self.create_subscription(
                Odometry, ref_odom_topic, self._ref_cb, 10)

        self.get_logger().info(
            f"gps_odom: '{fix_topic}' (NavSatFix) → '{odom_topic}' (Odometry), "
            f"frame '{self.frame_id}'"
        )

    def _imu_cb(self, msg) -> None:
        self._imu_yaw = _yaw_from_quat(msg.orientation)
        # Latch as early as possible: the offset must be captured at spawn while
        # the robot is still stationary, before wheel-odom heading can drift.
        self._try_latch_alignment()

    def _ref_cb(self, msg: Odometry) -> None:
        self._ref_yaw = _yaw_from_quat(msg.pose.pose.orientation)
        self._ref_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        self._try_latch_alignment()

    def _try_latch_alignment(self) -> bool:
        """Latch the ENU→map yaw once the heading sources are available.

        Returns True when an alignment is available."""
        if self._yaw_offset is not None:
            return True

        if not math.isnan(self.manual_yaw_offset):
            self._yaw_offset = self.manual_yaw_offset
            self._map_origin = (0.0, 0.0)
            self.get_logger().info(
                f"gps_odom: manual ENU→map yaw offset "
                f"{math.degrees(self._yaw_offset):.1f}°")
            return True

        # Automatic: ENU→map = (map heading) − (absolute ENU heading).
        if self._imu_yaw is None or self._ref_yaw is None:
            return False
        self._yaw_offset = self._ref_yaw - self._imu_yaw
        self._map_origin = self._ref_xy if self._ref_xy is not None else (0.0, 0.0)
        self.get_logger().info(
            f"gps_odom: aligned ENU→map yaw "
            f"{math.degrees(self._yaw_offset):.1f}° "
            f"(map={math.degrees(self._ref_yaw):.1f}°, "
            f"enu={math.degrees(self._imu_yaw):.1f}°), "
            f"origin=({self._map_origin[0]:.2f}, {self._map_origin[1]:.2f})")
        return True

    def _fix_cb(self, msg: NavSatFix) -> None:
        if math.isnan(msg.latitude) or math.isnan(msg.longitude):
            return

        # Hold off publishing until we can place GPS in the map frame, otherwise
        # the EKF gets a contradictory (rotated) position and diverges.
        if not self._try_latch_alignment():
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

        # Rotate the ENU offset into the map frame and shift by the robot's
        # map position at origin-latch time.
        c = math.cos(self._yaw_offset)
        s = math.sin(self._yaw_offset)
        x = self._map_origin[0] + c * east - s * north
        y = self._map_origin[1] + s * east + c * north

        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.frame_id
        out.child_frame_id = self.child_frame_id
        out.pose.pose.position.x = x
        out.pose.pose.position.y = y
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
        # Inflate X-Y covariance so a downstream EKF can be made to trust GPS
        # less (smoother estimate) without touching the raw sensor.
        cov[0] *= self.xy_cov_scale
        cov[7] *= self.xy_cov_scale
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
