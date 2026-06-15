#!/usr/bin/env python3
"""Launch the hand-rolled local and global EKF nodes."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('kalmanfilters')
    local_cfg = os.path.join(pkg, 'config', 'ekf_local.yaml')
    global_cfg = os.path.join(pkg, 'config', 'ekf_global.yaml')

    use_local = LaunchConfiguration('use_local')
    use_global = LaunchConfiguration('use_global')

    return LaunchDescription([
        DeclareLaunchArgument('use_local', default_value='true'),
        DeclareLaunchArgument('use_global', default_value='true'),

        Node(
            package='kalmanfilters',
            executable='ekf_local',
            name='ekf_local',
            output='screen',
            parameters=[local_cfg],
            condition=IfCondition(use_local),
        ),
        Node(
            package='kalmanfilters',
            executable='ekf_global',
            name='ekf_global',
            output='screen',
            parameters=[global_cfg],
            condition=IfCondition(use_global),
        ),
    ])
