import os

from ament_index_python.packages import get_package_share_directory, get_package_prefix

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    desc_pkg       = 'husky_description'
    bringup_pkg    = 'husky_bringup'
    sensor_sim_pkg = 'husky_sensor_sim'

    # Toggle the robot_localization EKF stack. Set false to run the sim with an
    # alternative localization stack (e.g. the custom kalmanfilters package),
    # which then owns the TF tree instead.
    use_rl = LaunchConfiguration('use_robot_localization')

    # Which world file (from husky_bringup/worlds/) to load.
    world_file = LaunchConfiguration('world_file')

    # Run gzclient alongside gzserver. The scripted scenario runner drives the
    # matrix headless (gui:=false) — across ~60 runs the GUI is pure overhead.
    gui = LaunchConfiguration('gui')

    # RNG seed for the three fault injectors' noise/spike/drop draws.
    # -1 (default) leaves `random` unseeded, i.e. the historical behaviour.
    # Declared as an int-typed ParameterValue because a bare LaunchConfiguration
    # substitution would arrive at the node as a string and fail the int
    # parameter declaration in seeding.apply_seed.
    # NOTE: this seeds only the injectors. Gazebo's own IMU/GPS sensor noise
    # comes from Gazebo's internal RNG (gzserver --seed) and is NOT covered —
    # see husky_sensor_sim/seeding.py for what this does and does not promise.
    seed = ParameterValue(LaunchConfiguration('seed'), value_type=int)

    desc_share       = get_package_share_directory(desc_pkg)
    bringup_share    = get_package_share_directory(bringup_pkg)
    sensor_sim_share = get_package_share_directory(sensor_sim_pkg)

    # Make Gazebo find husky meshes, plus the standalone aws_warehouse model
    # set (bucket, shelves, pallet jack, etc.) and the other standalone models
    # (cpr_agriculture, ambulance, etc.) used by the custom worlds.
    aws_warehouse_model_path = os.path.expanduser('~/gazebo_models/aws_warehouse')
    gazebo_models_root_path  = os.path.expanduser('~/gazebo_models')
    gazebo_model_path = os.path.join(get_package_prefix(desc_pkg), 'share') \
        + os.pathsep + aws_warehouse_model_path \
        + os.pathsep + gazebo_models_root_path
    if 'GAZEBO_MODEL_PATH' in os.environ:
        os.environ['GAZEBO_MODEL_PATH'] += os.pathsep + gazebo_model_path
    else:
        os.environ['GAZEBO_MODEL_PATH'] = gazebo_model_path

    ekf_clean_config         = os.path.join(bringup_share, 'config', 'ekf.yaml')
    # Overridable so a demo can run the noisy EKFs with a different config
    # (demo/demo_live.sh: IMU yaw rate only, same as the report's evaluation).
    ekf_noisy_config         = LaunchConfiguration('ekf_noisy_config')
    ekf_global_config        = os.path.join(bringup_share, 'config', 'ekf_global.yaml')
    ekf_global_noisy_config  = LaunchConfiguration('ekf_global_noisy_config')
    encoder_fault_config = os.path.join(sensor_sim_share, 'config', 'encoder_faults.yaml')
    imu_fault_config     = os.path.join(sensor_sim_share, 'config', 'imu_faults.yaml')
    gps_fault_config     = os.path.join(sensor_sim_share, 'config', 'gps_faults.yaml')

    # Robot state publisher (URDF → /robot_description + TF)
    rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(desc_share, 'launch', 'rsp.launch.py')),
        launch_arguments={'use_sim_time': 'true'}.items()
    )

    # Gazebo simulator — world file loads libgazebo_ros_state.so so that
    # /gazebo/model_states is published (needed for ground-truth plotters)
    world = PathJoinSubstitution([bringup_share, 'worlds', world_file])
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('gazebo_ros'),
                         'launch', 'gazebo.launch.py')),
        launch_arguments={'world': world, 'gui': gui}.items()
    )

    # Spawn husky into the simulation
    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description', '-entity', 'husky'],
        output='screen'
    )

    # Clean EKF: /wheel/odom + /imu/data → /odometry/ekf_clean
    # Owns the odom → base_footprint TF (publish_tf: true in config)
    ekf_clean = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_clean',
        output='screen',
        parameters=[ekf_clean_config, {'use_sim_time': True}],
        remappings=[('/odometry/filtered', '/odometry/ekf_clean')],
        condition=IfCondition(use_rl)
    )

    # Noisy EKF: /wheel/odom_noisy + /imu/data_noisy → /odometry/ekf_noisy
    # Does NOT publish TF — clean EKF already owns it
    ekf_noisy = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_noisy',
        output='screen',
        parameters=[ekf_noisy_config, {'use_sim_time': True}],
        remappings=[('/odometry/filtered', '/odometry/ekf_noisy')],
        condition=IfCondition(use_rl)
    )

    # Noisy wheel odometry — reads /joint_states, applies per-encoder fault models,
    # publishes /wheel/odom_noisy.  All faults OFF by default; inject at runtime:
    #   ros2 param set /noisy_wheel_odom rear_left.failure_mode dropout
    noisy_odom = Node(
        package='husky_sensor_sim',
        executable='noisy_wheel_odom',
        name='noisy_wheel_odom',
        output='screen',
        parameters=[encoder_fault_config, {'use_sim_time': True, 'seed': seed}],
    )

    # IMU fault injector — passes /imu/data through with configurable faults,
    # publishes /imu/data_noisy.  All faults OFF by default; inject at runtime:
    #   ros2 param set /imu_fault_injector failure_mode dropout
    imu_fault_injector = Node(
        package='husky_sensor_sim',
        executable='imu_fault_injector',
        name='imu_fault_injector',
        output='screen',
        parameters=[imu_fault_config, {'use_sim_time': True, 'seed': seed}],
    )

    # GPS fault injector — passes /gps/fix through with configurable faults,
    # publishes /gps/fix_noisy.  All faults OFF by default; inject at runtime:
    #   ros2 param set /gps_fault_injector failure_mode dropout
    gps_fault_injector = Node(
        package='husky_sensor_sim',
        executable='gps_fault_injector',
        name='gps_fault_injector',
        output='screen',
        parameters=[gps_fault_config, {'use_sim_time': True, 'seed': seed}],
    )

    # ENU→map yaw applied by gps_odom. The Gazebo GPS sensor reports lat/lon
    # rotated 180° from the ENU world frame (see GPS_ODOM_FRAME.md), so a fixed
    # π offset is required to map east/north onto the map frame. This overrides
    # gps_odom's automatic IMU/odom alignment, which cannot detect the flip.
    GPS_ENU_TO_MAP_YAW = 3.141592653589793

    # Multiplier on the GPS X-Y covariance published to the global EKF. The raw
    # RTK fix is ±0.1 m (var 0.01); at this accuracy we want the EKF to trust GPS
    # directly, so the covariance is left at the raw sensor value (1.0). Raise it
    # to smooth a jumpier estimate; lower for snappier tracking.
    GPS_XY_COV_SCALE = 1.0

    # GPS → local XY odometry (clean): /gps/fix → /odometry/gps_clean (map frame)
    gps_odom_clean = Node(
        package='husky_sensor_sim',
        executable='gps_odom',
        name='gps_odom_clean',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'fix_topic': '/gps/fix',
            'odom_topic': '/odometry/gps_clean',
            'frame_id': 'map',
            'yaw_offset': GPS_ENU_TO_MAP_YAW,
            'xy_cov_scale': GPS_XY_COV_SCALE,
        }],
    )

    # GPS → local XY odometry (noisy): /gps/fix_noisy → /odometry/gps_noisy
    gps_odom_noisy = Node(
        package='husky_sensor_sim',
        executable='gps_odom',
        name='gps_odom_noisy',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'fix_topic': '/gps/fix_noisy',
            'odom_topic': '/odometry/gps_noisy',
            'frame_id': 'map',
            'yaw_offset': GPS_ENU_TO_MAP_YAW,
            'xy_cov_scale': GPS_XY_COV_SCALE,
        }],
    )

    # Global EKF (clean): /wheel/odom + /imu/data + /odometry/gps_clean
    #   → /odometry/ekf_global_clean.  Owns the map → odom TF (publish_tf: true).
    ekf_global = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_global',
        output='screen',
        parameters=[ekf_global_config, {'use_sim_time': True}],
        remappings=[('/odometry/filtered', '/odometry/ekf_global_clean')],
        condition=IfCondition(use_rl)
    )

    # Global EKF (noisy): /wheel/odom_noisy + /imu/data_noisy + /odometry/gps_noisy
    #   → /odometry/ekf_global_noisy.  Does NOT publish TF.
    ekf_global_noisy = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_global_noisy',
        output='screen',
        parameters=[ekf_global_noisy_config, {'use_sim_time': True}],
        remappings=[('/odometry/filtered', '/odometry/ekf_global_noisy')],
        condition=IfCondition(use_rl)
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_robot_localization', default_value='true',
            description='Run the robot_localization EKF stack (clean+noisy, '
                        'local+global). Set false to free the TF tree for an '
                        'alternative localization stack.'),
        DeclareLaunchArgument(
            'world_file', default_value='empty.world',
            description='World file name (from husky_bringup/worlds/) to load.'),
        DeclareLaunchArgument(
            'gui', default_value='true',
            description='Run gzclient. Set false for headless batch runs.'),
        DeclareLaunchArgument(
            'ekf_noisy_config',
            default_value=os.path.join(bringup_share, 'config', 'ekf_noisy.yaml'),
            description='Params file for the noisy local robot_localization EKF.'),
        DeclareLaunchArgument(
            'ekf_global_noisy_config',
            default_value=os.path.join(bringup_share, 'config', 'ekf_global_noisy.yaml'),
            description='Params file for the noisy global robot_localization EKF.'),
        DeclareLaunchArgument(
            'seed', default_value='-1',
            description='RNG seed for the fault injectors (-1 = unseeded). '
                        'Seeds the injectors only, not Gazebo sensor noise.'),
        rsp,
        gazebo,
        spawn_entity,
        ekf_clean,
        ekf_noisy,
        ekf_global,
        ekf_global_noisy,
        noisy_odom,
        imu_fault_injector,
        gps_fault_injector,
        gps_odom_clean,
        gps_odom_noisy,
    ])
