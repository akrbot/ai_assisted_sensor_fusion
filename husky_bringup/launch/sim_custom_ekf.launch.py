"""Run the simulation with ONLY the custom kalmanfilters EKF stack.

The robot_localization stack is disabled (use_robot_localization:=false), so the
custom EKF nodes own the TF tree:
  - ekf_local  : odom -> base_footprint  (publish_tf:=true, world_frame=odom)
  - ekf_global : map  -> odom            (publish_tf:=true, world_frame=map)

The custom global derives map->odom from the local filter's odom->base, so both
nodes must run together for a valid TF tree.

Outputs:
  /odometry/ekf_local    custom local  (wheel + IMU)
  /odometry/ekf_global   custom global (wheel + IMU + GPS)

Usage:
  ros2 launch husky_bringup sim_custom_ekf.launch.py
  ros2 launch husky_bringup sim_custom_ekf.launch.py plot:=true

  # headless, seeded, for the scripted scenario runner (aiasf_scenarios)
  ros2 launch husky_bringup sim_custom_ekf.launch.py \
      world_file:=empty.world seed:=1234 gui:=false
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

    # Passed straight through to sim.launch.py, which declares and documents
    # all three. They are re-declared here rather than left to the include
    # because a launch argument is not inherited by the parent's CLI: without
    # these, `sim_custom_ekf.launch.py gui:=false` fails as an unknown
    # argument, and the scenario runner (aiasf_scenarios/run_scenario.py) has
    # no way to drive a headless, seeded run.
    world_file = LaunchConfiguration('world_file')
    gui = LaunchConfiguration('gui')
    seed = LaunchConfiguration('seed')

    path_plot_cfg = os.path.join(plotter_share, 'config', 'path_plot.yaml')
    error_plot_cfg = os.path.join(plotter_share, 'config', 'error_plot.yaml')
    error_time_plot_cfg = os.path.join(
        plotter_share, 'config', 'error_time_plot.yaml')

    ekf_local_cfg = os.path.join(kf_share, 'config', 'ekf_local.yaml')
    ekf_global_cfg = os.path.join(kf_share, 'config', 'ekf_global.yaml')

    # Sim WITHOUT robot_localization — the custom stack owns TF.
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(bringup_share, 'launch', 'sim.launch.py')),
        launch_arguments={
            'use_robot_localization': 'false',
            'world_file': world_file,
            'gui': gui,
            'seed': seed,
        }.items()
    )

    # Custom local EKF — owns odom -> base_footprint.
    ekf_local_custom = Node(
        package='kalmanfilters',
        executable='ekf_local',
        name='ekf_local',
        output='screen',
        parameters=[ekf_local_cfg, {'use_sim_time': True, 'publish_tf': True}],
    )

    # Custom global EKF — owns map -> odom.
    ekf_global_custom = Node(
        package='kalmanfilters',
        executable='ekf_global',
        name='ekf_global',
        output='screen',
        parameters=[ekf_global_cfg, {'use_sim_time': True, 'publish_tf': True}],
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
        DeclareLaunchArgument(
            'world_file', default_value='empty.world',
            description='World file name (from husky_bringup/worlds/) to load.'),
        DeclareLaunchArgument(
            'gui', default_value='true',
            description='Run gzclient. Set false for headless batch runs.'),
        DeclareLaunchArgument(
            'seed', default_value='-1',
            description='RNG seed for the fault injectors (-1 = unseeded). '
                        'Seeds the injectors only, not Gazebo sensor noise.'),
        sim,
        ekf_local_custom,
        ekf_global_custom,
        path_plot,
        error_plot,
        error_time_plot,
    ])
