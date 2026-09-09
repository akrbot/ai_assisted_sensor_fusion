#!/usr/bin/env python3
"""
Local (odom-frame) EKF: fuses wheel odometry + IMU.

Continuous, smooth, drifts slowly. Owns the odom->base_footprint TF.
Mirrors the role of robot_localization's local ekf in this repo.
"""

import rclpy

from .ekf_node_base import EkfNodeBase


class EkfLocalNode(EkfNodeBase):
    def __init__(self):
        super().__init__('ekf_local')

    def configure_sensors(self):
        # 15-bool configs, same layout as robot_localization.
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

        self.add_odom_source(
            self.get_parameter('odom0').value,
            self.get_parameter('odom0_config').value,
            sensor_id='odom0')
        self.add_imu_source(
            self.get_parameter('imu0').value,
            self.get_parameter('imu0_config').value,
            sensor_id='imu0')


def main(args=None):
    rclpy.init(args=args)
    node = EkfLocalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
