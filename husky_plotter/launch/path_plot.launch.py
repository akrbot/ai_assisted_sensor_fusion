import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory('husky_plotter'), 'config', 'path_plot.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'config', default_value=default_config,
            description='Path to the path-plotter params YAML. Edit that file '
                        'to change which sources are plotted.'),

        Node(
            package='husky_plotter',
            executable='realtime_path_plotter',
            name='realtime_path_plotter_node',
            output='screen',
            parameters=[LaunchConfiguration('config')],
        ),
    ])
