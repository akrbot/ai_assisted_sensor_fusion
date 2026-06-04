from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_name', default_value='husky',
                              description='Model name in /gazebo/model_states'),
        DeclareLaunchArgument('rate', default_value='30.0',
                              description='Plot refresh rate in Hz'),

        Node(
            package='husky_plotter',
            executable='realtime_error_plotter',
            name='realtime_error_plotter_node',
            output='screen',
            parameters=[{
                'robot_name': LaunchConfiguration('robot_name'),
                'rate':       LaunchConfiguration('rate'),
            }]
        ),
    ])
