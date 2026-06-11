import os

from ament_index_python.packages import get_package_share_directory, get_package_prefix

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    desc_pkg       = 'husky_description'
    bringup_pkg    = 'husky_bringup'
    sensor_sim_pkg = 'husky_sensor_sim'

    desc_share       = get_package_share_directory(desc_pkg)
    bringup_share    = get_package_share_directory(bringup_pkg)
    sensor_sim_share = get_package_share_directory(sensor_sim_pkg)

    # Make Gazebo find husky meshes
    gazebo_model_path = os.path.join(get_package_prefix(desc_pkg), 'share')
    if 'GAZEBO_MODEL_PATH' in os.environ:
        os.environ['GAZEBO_MODEL_PATH'] += os.pathsep + gazebo_model_path
    else:
        os.environ['GAZEBO_MODEL_PATH'] = gazebo_model_path

    ekf_clean_config  = os.path.join(bringup_share,    'config', 'ekf.yaml')
    ekf_noisy_config  = os.path.join(bringup_share,    'config', 'ekf_noisy.yaml')
    encoder_fault_config = os.path.join(sensor_sim_share, 'config', 'encoder_faults.yaml')
    imu_fault_config     = os.path.join(sensor_sim_share, 'config', 'imu_faults.yaml')

    # Robot state publisher (URDF → /robot_description + TF)
    rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(desc_share, 'launch', 'rsp.launch.py')),
        launch_arguments={'use_sim_time': 'true'}.items()
    )

    # Gazebo simulator — world file loads libgazebo_ros_state.so so that
    # /gazebo/model_states is published (needed for ground-truth plotters)
    world = os.path.join(bringup_share, 'worlds', 'empty.world')
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('gazebo_ros'),
                         'launch', 'gazebo.launch.py')),
        launch_arguments={'world': world}.items()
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
        remappings=[('/odometry/filtered', '/odometry/ekf_clean')]
    )

    # Noisy EKF: /wheel/odom_noisy + /imu/data_noisy → /odometry/ekf_noisy
    # Does NOT publish TF — clean EKF already owns it
    ekf_noisy = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_noisy',
        output='screen',
        parameters=[ekf_noisy_config, {'use_sim_time': True}],
        remappings=[('/odometry/filtered', '/odometry/ekf_noisy')]
    )

    # Noisy wheel odometry — reads /joint_states, applies per-encoder fault models,
    # publishes /wheel/odom_noisy.  All faults OFF by default; inject at runtime:
    #   ros2 param set /noisy_wheel_odom rear_left.failure_mode dropout
    noisy_odom = Node(
        package='husky_sensor_sim',
        executable='noisy_wheel_odom',
        name='noisy_wheel_odom',
        output='screen',
        parameters=[encoder_fault_config, {'use_sim_time': True}],
    )

    # IMU fault injector — passes /imu/data through with configurable faults,
    # publishes /imu/data_noisy.  All faults OFF by default; inject at runtime:
    #   ros2 param set /imu_fault_injector failure_mode dropout
    imu_fault_injector = Node(
        package='husky_sensor_sim',
        executable='imu_fault_injector',
        name='imu_fault_injector',
        output='screen',
        parameters=[imu_fault_config, {'use_sim_time': True}],
    )

    return LaunchDescription([
        rsp,
        gazebo,
        spawn_entity,
        ekf_clean,
        ekf_noisy,
        noisy_odom,
        imu_fault_injector,
    ])
