#!/usr/bin/env python3
"""
cmd_vel safety watchdog.

libgazebo_ros_diff_drive (and most real diff-drive bases) apply whatever
Twist they last received and keep applying it forever — there is no
built-in timeout. teleop_twist_joy only sends a single zero-Twist message
at the instant the deadman button is released; if that one message is
ever dropped or delayed (dead USB poll, DDS hiccup, a joystick that
doesn't recenter within its deadzone), the robot keeps driving at the
last commanded velocity with nothing to stop it.

This node sits between the joystick's raw output and the robot: it
passes Twist messages through immediately, but if none arrive for
longer than `timeout` seconds it publishes a zero Twist itself, so the
robot always coasts to a stop shortly after the joystick goes quiet.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class CmdVelWatchdog(Node):

    def __init__(self) -> None:
        super().__init__('cmd_vel_watchdog')

        self.declare_parameter('timeout', 0.5)
        self.declare_parameter('input_topic', '/cmd_vel_joy')
        self.declare_parameter('output_topic', '/cmd_vel')

        self._timeout = self.get_parameter('timeout').value
        input_topic = self.get_parameter('input_topic').value
        output_topic = self.get_parameter('output_topic').value

        self._pub = self.create_publisher(Twist, output_topic, 10)
        self._sub = self.create_subscription(
            Twist, input_topic, self._cmd_vel_cb, 10)

        self._last_received = self.get_clock().now()
        self._stopped = True  # avoid publishing zero before any command arrives

        self.create_timer(0.1, self._check_timeout)

        self.get_logger().info(
            f'cmd_vel_watchdog ready: {input_topic} -> {output_topic}, '
            f'stops the robot after {self._timeout:.2f}s of silence'
        )

    def _cmd_vel_cb(self, msg: Twist) -> None:
        self._last_received = self.get_clock().now()
        self._stopped = False
        self._pub.publish(msg)

    def _check_timeout(self) -> None:
        if self._stopped:
            return
        elapsed = (self.get_clock().now() - self._last_received).nanoseconds * 1e-9
        if elapsed > self._timeout:
            self.get_logger().warn(
                f'cmd_vel_watchdog: no joystick command for {elapsed:.2f}s, stopping robot')
            self._pub.publish(Twist())
            self._stopped = True


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CmdVelWatchdog()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
