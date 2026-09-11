import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    default_config = os.path.join(
        get_package_share_directory('husky_plotter'), 'config',
        'error_time_plot.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'config', default_value=default_config,
            description='Path to the error-vs-time plotter params YAML. Edit '
                        'that file to change which sources are plotted.'),
        # The X-axis is the node clock, so this should match the sim (true
        # while Gazebo is running). With true and no /clock, nothing plots.
        DeclareLaunchArgument(
            'use_sim_time', default_value='true',
            description='Use the Gazebo /clock for the time axis.'),

        Node(
            package='husky_plotter',
            executable='realtime_error_time_plotter',
            name='realtime_error_time_plotter_node',
            output='screen',
            parameters=[
                LaunchConfiguration('config'),
                {'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool)},
            ],
        ),
    ])
