#!/usr/bin/env python3
"""
IMU-only dead-reckoning node.

Integrates angular_velocity.z and linear_acceleration.x/y from a sensor_msgs/Imu
topic to produce a nav_msgs/Odometry estimate. Runs two independent integrators:
one for the clean IMU (/imu/data) and one for the fault-injected IMU (/imu/data_noisy).

Published topics:
  /imu/odom_clean  — odometry from clean /imu/data
  /imu/odom_noisy  — odometry from fault-injected /imu/data_noisy

Dead-reckoning model (2D, ground robot):
  θ   ← θ + ω_z · dt                       (gyro Z integration)
  a_w = R(θ) · [ax_b, ay_b]ᵀ               (body→world rotation)
  v   ← v + a_w · dt                        (velocity integration)
  p   ← p + v · dt                          (position integration)

Important: double integration of accelerometer bias causes position drift that
grows quadratically with time. This is intentional — the node exists to show
how quickly IMU-only odometry diverges compared to wheel odometry, and how
much worse it gets under fault injection.
"""

import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry


class ImuIntegrator:
    """Stateful 2D dead-reckoning integrator for one IMU stream."""

    def __init__(self) -> None:
        self.x:     float = 0.0
        self.y:     float = 0.0
        self.theta: float = 0.0
        self.vx:    float = 0.0
        self.vy:    float = 0.0
        self._last_stamp = None

    def update(self, msg: Imu):
        """
        Integrate one IMU message.
        Returns (x, y, theta, vx, vy) or None on the very first call.
        """
        stamp = msg.header.stamp
        if self._last_stamp is None:
            self._last_stamp = stamp
            return None

        dt = (stamp.sec  - self._last_stamp.sec) + \
             (stamp.nanosec - self._last_stamp.nanosec) * 1e-9
        self._last_stamp = stamp

        if dt <= 0.0 or dt > 0.5:
            return None

        gyro_z = msg.angular_velocity.z
        ax_b   = msg.linear_acceleration.x
        ay_b   = msg.linear_acceleration.y

        # Heading from gyro Z
        self.theta += gyro_z * dt
        self.theta  = math.atan2(math.sin(self.theta), math.cos(self.theta))

        # Rotate body-frame acceleration into world frame
        ct, st = math.cos(self.theta), math.sin(self.theta)
        ax_w = ax_b * ct - ay_b * st
        ay_w = ax_b * st + ay_b * ct

        # Euler integrate velocity and position
        self.vx += ax_w * dt
        self.vy += ay_w * dt
        self.x  += self.vx * dt
        self.y  += self.vy * dt

        return (self.x, self.y, self.theta, self.vx, self.vy)


class ImuDeadReckoningNode(Node):

    def __init__(self) -> None:
        super().__init__('imu_dead_reckoning')

        self._clean = ImuIntegrator()
        self._noisy = ImuIntegrator()

        self._pub_clean = self.create_publisher(Odometry, '/imu/odom_clean', 10)
        self._pub_noisy = self.create_publisher(Odometry, '/imu/odom_noisy', 10)

        self.create_subscription(Imu, '/imu/data',       self._clean_cb, 10)
        self.create_subscription(Imu, '/imu/data_noisy', self._noisy_cb, 10)

        self.get_logger().info(
            'ImuDeadReckoningNode ready\n'
            '  /imu/data       → /imu/odom_clean\n'
            '  /imu/data_noisy → /imu/odom_noisy'
        )

    def _clean_cb(self, msg: Imu) -> None:
        result = self._clean.update(msg)
        if result is not None:
            self._publish(self._pub_clean, msg.header.stamp, *result)

    def _noisy_cb(self, msg: Imu) -> None:
        result = self._noisy.update(msg)
        if result is not None:
            self._publish(self._pub_noisy, msg.header.stamp, *result)

    def _publish(self, pub, stamp, x, y, theta, vx, vy) -> None:
        odom = Odometry()
        odom.header.stamp    = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id  = 'base_link'

        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = 0.0

        half = theta * 0.5
        odom.pose.pose.orientation.x = 0.0
        odom.pose.pose.orientation.y = 0.0
        odom.pose.pose.orientation.z = math.sin(half)
        odom.pose.pose.orientation.w = math.cos(half)

        odom.twist.twist.linear.x  = vx
        odom.twist.twist.linear.y  = vy

        pub.publish(odom)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ImuDeadReckoningNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
