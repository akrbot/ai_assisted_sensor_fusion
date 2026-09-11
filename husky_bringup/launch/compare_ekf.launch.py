"""Compare the robot_localization EKF stack against the custom kalmanfilters
package, side by side, in the same simulation.

This includes the full sim (Gazebo + Husky + fault injectors + gps_odom +
robot_localization clean/noisy local/global EKFs) and adds the two custom EKF
nodes from the `kalmanfilters` package on top.

TF ownership:
  - robot_localization's clean stack owns the whole TF tree
    (ekf_clean: odom->base_footprint, ekf_global: map->odom).
  - Every other EKF (RL noisy + both custom) runs with publish_tf:=false and
    only publishes its odometry topic. This avoids competing TF publishers.
    The plotters read topics directly, so they don't need TF anyway.

Topics for comparison:
  /odometry/ekf_clean         RL local  clean
  /odometry/ekf_noisy         RL local  noisy
  /odometry/ekf_global_clean  RL global clean
  /odometry/ekf_global_noisy  RL global noisy
  /odometry/ekf_local         custom local   (kalmanfilters)
  /odometry/ekf_global        custom global  (kalmanfilters)

Usage:
  ros2 launch husky_bringup compare_ekf.launch.py
  ros2 launch husky_bringup compare_ekf.launch.py plot:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bringup_share = get_package_share_directory('husky_bringup')
    kf_share = get_package_share_directory('kalmanfilters')
    plotter_share = get_package_share_directory('husky_plotter')

    plot = LaunchConfiguration('plot')

    path_plot_cfg = os.path.join(plotter_share, 'config', 'path_plot.yaml')
    error_plot_cfg = os.path.join(plotter_share, 'config', 'error_plot.yaml')
    error_time_plot_cfg = os.path.join(
        plotter_share, 'config', 'error_time_plot.yaml')

    ekf_local_cfg = os.path.join(kf_share, 'config', 'ekf_local.yaml')
    ekf_global_cfg = os.path.join(kf_share, 'config', 'ekf_global.yaml')

    # Full sim WITH the robot_localization stack (it owns TF).
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bringup_share, 'launch', 'sim.launch.py')),
        launch_arguments={'use_robot_localization': 'true'}.items()
    )

    # Custom local EKF — wheel + IMU. publish_tf off (RL clean owns odom->base).
    ekf_local_custom = Node(
        package='kalmanfilters',
        executable='ekf_local',
        name='ekf_local_custom',
        output='screen',
        parameters=[ekf_local_cfg, {'use_sim_time': True, 'publish_tf': False}],
    )

    # Custom global EKF — wheel + IMU + GPS. publish_tf off (RL global owns map->odom).
    ekf_global_custom = Node(
        package='kalmanfilters',
        executable='ekf_global',
        name='ekf_global_custom',
        output='screen',
        parameters=[ekf_global_cfg, {'use_sim_time': True, 'publish_tf': False}],
    )

    path_plot = Node(
        package='husky_plotter',
        executable='realtime_path_plotter',
        name='realtime_path_plotter_node',
        output='screen',
        parameters=[path_plot_cfg, {'use_sim_time': True}],
        condition=IfCondition(plot),
    )
    error_plot = Node(
        package='husky_plotter',
        executable='realtime_error_plotter',
        name='realtime_error_plotter_node',
        output='screen',
        parameters=[error_plot_cfg, {'use_sim_time': True}],
        condition=IfCondition(plot),
    )
    error_time_plot = Node(
        package='husky_plotter',
        executable='realtime_error_time_plotter',
        name='realtime_error_time_plotter_node',
        output='screen',
        parameters=[error_time_plot_cfg, {'use_sim_time': True}],
        condition=IfCondition(plot),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'plot', default_value='false',
            description='Also start the path, error and error-vs-time plotters.'),
        sim,
        ekf_local_custom,
        ekf_global_custom,
        path_plot,
        error_plot,
        error_time_plot,
    ])
