import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory('husky_sensor_sim'),
        'config', 'imu_faults.yaml')

    imu_fault_injector = Node(
        package='husky_sensor_sim',
        executable='imu_fault_injector',
        name='imu_fault_injector',
        output='screen',
        parameters=[config, {'use_sim_time': True,
                             'seed': ParameterValue(
                                 LaunchConfiguration('seed'), value_type=int)}],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'seed', default_value='-1',
            description='RNG seed for this injector (-1 = unseeded).'),
        imu_fault_injector,
    ])
