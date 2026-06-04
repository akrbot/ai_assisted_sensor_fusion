import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory('husky_sensor_sim'),
        'config', 'encoder_faults.yaml')

    noisy_odom = Node(
        package='husky_sensor_sim',
        executable='noisy_wheel_odom',
        name='noisy_wheel_odom',
        output='screen',
        parameters=[config, {'use_sim_time': True}],
    )

    return LaunchDescription([noisy_odom])
