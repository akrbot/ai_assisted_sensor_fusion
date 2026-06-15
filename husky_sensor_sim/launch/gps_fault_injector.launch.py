import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory('husky_sensor_sim'),
        'config', 'gps_faults.yaml')

    gps_fault_injector = Node(
        package='husky_sensor_sim',
        executable='gps_fault_injector',
        name='gps_fault_injector',
        output='screen',
        parameters=[config, {'use_sim_time': True}],
    )

    return LaunchDescription([gps_fault_injector])
