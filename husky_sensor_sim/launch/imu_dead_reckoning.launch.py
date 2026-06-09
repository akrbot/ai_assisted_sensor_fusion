from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='husky_sensor_sim',
            executable='imu_dead_reckoning',
            name='imu_dead_reckoning',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
    ])
