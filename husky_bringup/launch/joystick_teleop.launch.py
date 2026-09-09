import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bringup_pkg = 'husky_bringup'
    bringup_share = get_package_share_directory(bringup_pkg)
    default_joy_config = os.path.join(bringup_share, 'config', 'teleop_joy_logitech.yaml')

    joy_config = LaunchConfiguration('joy_config')
    joy_dev_id = LaunchConfiguration('joy_dev_id')
    cmd_vel_topic = LaunchConfiguration('cmd_vel_topic')
    watchdog_timeout = LaunchConfiguration('watchdog_timeout')

    # teleop_twist_joy publishes here (not directly to cmd_vel_topic) so the
    # watchdog below can guarantee a stop even if a message gets dropped.
    raw_cmd_vel_topic = '/cmd_vel_joy'

    # Raw joystick driver — reads /dev/input/js<joy_dev_id> and publishes /joy
    joy_node = Node(
        package='joy',
        executable='joy_node',
        name='joy_node',
        output='screen',
        parameters=[{
            'device_id': joy_dev_id,
            'deadzone': 0.05,
            'autorepeat_rate': 20.0,
        }],
    )

    # /joy -> geometry_msgs/Twist. Deadman (enable_button) must be held to drive;
    # see config/teleop_joy_logitech.yaml for the Logitech Dual Action button map.
    teleop_node = Node(
        package='teleop_twist_joy',
        executable='teleop_node',
        name='teleop_twist_joy_node',
        output='screen',
        parameters=[joy_config],
        remappings=[('/cmd_vel', raw_cmd_vel_topic)],
    )

    # Guarantees the robot stops if the joystick goes quiet (deadman released,
    # controller unplugged, dropped message) — see cmd_vel_watchdog.py for why
    # this is needed: the Gazebo diff-drive plugin has no cmd_vel timeout of
    # its own.
    watchdog_node = Node(
        package='husky_bringup',
        executable='cmd_vel_watchdog.py',
        name='cmd_vel_watchdog',
        output='screen',
        parameters=[{
            'timeout': watchdog_timeout,
            'input_topic': raw_cmd_vel_topic,
            'output_topic': cmd_vel_topic,
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'joy_config', default_value=default_joy_config,
            description='Path to the teleop_twist_joy button/axis mapping YAML.'),
        DeclareLaunchArgument(
            'joy_dev_id', default_value='0',
            description='Joystick device index — 0 maps to /dev/input/js0.'),
        DeclareLaunchArgument(
            'cmd_vel_topic', default_value='/cmd_vel',
            description='Twist output topic sent to the Husky base.'),
        DeclareLaunchArgument(
            'watchdog_timeout', default_value='0.5',
            description='Seconds of silence from the joystick before the '
                        'watchdog force-stops the robot.'),
        joy_node,
        teleop_node,
        watchdog_node,
    ])
