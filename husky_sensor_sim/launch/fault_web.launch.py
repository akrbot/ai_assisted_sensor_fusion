from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    port = ParameterValue(LaunchConfiguration('port'), value_type=int)
    host = ParameterValue(LaunchConfiguration('host'), value_type=str)

    fault_web = Node(
        package='husky_sensor_sim',
        executable='fault_web',
        name='fault_web',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'port': port,
            'host': host,
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'port', default_value='8080',
            description='HTTP port for the fault dashboard.'),
        DeclareLaunchArgument(
            'host', default_value='0.0.0.0',
            description='Bind address (0.0.0.0 = reachable from other hosts).'),
        fault_web,
    ])
