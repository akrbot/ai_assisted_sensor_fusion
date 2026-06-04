# Husky Simulation Workspace

ROS 2 simulation stack for the Clearpath Husky UGV. Three packages with clear separation of concerns: robot description, runtime bringup, and localization plotters.

---

## Package Overview

```
husky/
├── husky_description/   # URDF, meshes, Gazebo plugins — no runtime deps
├── husky_bringup/       # Launch files, EKF config, world file
└── husky_plotter/       # Real-time localization visualisation tools
```

---

## husky_description

**What it does:** Defines the physical robot — geometry, kinematics, sensors, and Gazebo simulation plugins. Nothing runtime lives here; any package that needs the URDF can depend on this without pulling in the full stack.

### Key files

| File | Purpose |
|---|---|
| `urdf/husky.urdf.xacro` | Root URDF. Assembles base, wheels, decorations, IMU, and Gazebo plugins |
| `urdf/wheel.urdf.xacro` | Wheel link + joint macro (`husky_wheel`) |
| `urdf/decorations.urdf.xacro` | Top plate, bumpers, user rail visual links |
| `urdf/gazebo.control.xacro` | Diff-drive Gazebo plugin — reads `/cmd_vel`, publishes `/wheel/odom` |
| `urdf/imu.xacro` | IMU link fixed to `base_link` + Gazebo IMU sensor plugin |
| `urdf/accessories/` | Optional sensor mounts (LiDAR, RealSense, Hokuyo, sensor arch) |
| `launch/rsp.launch.py` | Starts `robot_state_publisher` + `joint_state_publisher` |
| `launch/launch_sim.launch.py` | Minimal sim: RSP + Gazebo + spawn (no EKF — useful for URDF debugging) |

### Robot dimensions

| Property | Value |
|---|---|
| Wheelbase | 0.512 m |
| Track width | 0.555 m |
| Wheel radius | 0.1651 m |
| Wheel width | 0.1143 m |
| Robot mass | 46.034 kg |

### Gazebo plugins loaded

**`libgazebo_ros_diff_drive.so`** (`gazebo.control.xacro`)
- Reads: `/cmd_vel` (`geometry_msgs/Twist`)
- Publishes: `/wheel/odom` (`nav_msgs/Odometry`) — raw wheel encoder odometry
- Does NOT publish the `odom → base_footprint` TF (the EKF does that)
- Update rate: 500 Hz
- Max torque: 200 Nm, max wheel acceleration: 10 rad/s²

**`libgazebo_ros_imu_sensor.so`** (`imu.xacro`)
- Publishes: `/imu/data` (`sensor_msgs/Imu`) at 100 Hz
- Mounted at `base_link` origin + 0.1 m in Z
- Angular velocity noise: σ = 1e-3 rad/s, bias = 1e-5 rad/s
- Linear acceleration noise: σ = 1e-2 m/s², bias = 0.01 m/s²
- Orientation covariance: 0.0017 rad² (set explicitly so `robot_localization` weights it correctly)

---

## husky_bringup

**What it does:** Runtime assembly point. Owns all launch files that bring up the full system, the EKF configuration, and the Gazebo world file. When you add Nav2 or other runtime components, their configs go here too.

### Key files

| File | Purpose |
|---|---|
| `launch/sim.launch.py` | **Main launch file** — full simulation stack |
| `config/ekf.yaml` | `robot_localization` EKF parameters |
| `worlds/empty.world` | Gazebo world with ground plane + sun + `gazebo_ros_state` plugin |

### sim.launch.py — what it starts

| Node | Package | Role |
|---|---|---|
| `robot_state_publisher` | `robot_state_publisher` | Publishes URDF to `/robot_description`, broadcasts static TFs |
| `joint_state_publisher` | `joint_state_publisher` | Publishes wheel joint states |
| `gzserver` / `gzclient` | `gazebo_ros` | Physics sim + GUI, loads `empty.world` |
| `spawn_entity.py` | `gazebo_ros` | Spawns husky model from `/robot_description` |
| `ekf_node` | `robot_localization` | Fuses `/wheel/odom` + `/imu/data` → `/odometry/local` |

### EKF configuration (`config/ekf.yaml`)

**Filter:** `ekf_filter_node_local` — operates in the `odom` frame (local odometry, no map).

**Sensor fusion:**

| Sensor | Topic | What is fused |
|---|---|---|
| Wheel odometry | `/wheel/odom` | Forward velocity (`vx`), yaw rate (`vyaw`) |
| IMU | `/imu/data` | Yaw orientation, yaw rate |

**What is NOT fused and why:**

| Signal | Reason excluded |
|---|---|
| IMU linear acceleration | Double-integration of accelerometer noise causes position drift on a stationary robot |
| IMU roll / pitch | Irrelevant for a 2D ground robot (`two_d_mode: true`) |
| Wheel vy (lateral velocity) | Diff-drive physically cannot move sideways |

**Output:**
- Topic: `/odometry/local` (`nav_msgs/Odometry`)
- TF: `odom → base_footprint` (published by EKF, NOT by the diff-drive plugin)
- Frequency: 50 Hz

**Key parameters:**

| Parameter | Value | Meaning |
|---|---|---|
| `two_d_mode` | `true` | Ignores Z, roll, pitch — correct for ground robots |
| `sensor_timeout` | 0.1 s | Declares sensor lost if no message in 100 ms |
| `imu0_remove_gravitational_acceleration` | `true` | Subtracts 9.81 m/s² from Z accel |
| `imu0_pose_rejection_threshold` | 2.0 | Rejects IMU orientation if Mahalanobis distance > 2σ |
| `imu0_twist_rejection_threshold` | 1.0 | Rejects IMU rate if Mahalanobis distance > 1σ |

### TF tree

```
map
 └── odom                   ← published by EKF (ekf_filter_node_local)
      └── base_footprint     ← published by EKF
           └── base_link     ← from URDF (fixed joint)
                ├── imu_link
                ├── front_left_wheel
                ├── front_right_wheel
                ├── rear_left_wheel
                └── rear_right_wheel
```

### Topic summary

| Topic | Type | Publisher | Subscriber |
|---|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | user / teleop | `diff_drive` plugin |
| `/wheel/odom` | `nav_msgs/Odometry` | `diff_drive` plugin | `ekf_node` |
| `/imu/data` | `sensor_msgs/Imu` | `imu_plugin` | `ekf_node` |
| `/odometry/local` | `nav_msgs/Odometry` | `ekf_node` | plotters / nav |
| `/gazebo/model_states` | `gazebo_msgs/ModelStates` | `gazebo_ros_state` | plotters (ground truth) |
| `/robot_description` | `std_msgs/String` | `robot_state_publisher` | Gazebo spawner |

---

## husky_plotter

**What it does:** Real-time localization visualisation. Two independent PyQtGraph windows comparing wheel odometry and EKF output against Gazebo ground truth. Run alongside the simulation — they subscribe to live topics and need no extra setup.

### Nodes

#### `realtime_path_plotter`

Top-down XY position plot showing where the robot has been according to three sources simultaneously.

| Source | Topic | Style |
|---|---|---|
| Ground truth (Gazebo) | `/gazebo/model_states` | Blue, solid, 12px dot |
| Wheel odometry | `/wheel/odom` | Orange, dotted line |
| EKF local | `/odometry/local` | Green, dashed line |

Parameters:

| Parameter | Default | Description |
|---|---|---|
| `robot_name` | `husky` | Model name in `/gazebo/model_states` |
| `size` | `20.0` | Plot side length in metres (centred on origin) |
| `rate` | `30.0` | Refresh rate in Hz |

#### `realtime_error_plotter`

Two time-series subplots showing localization error of each source against ground truth, over a fixed **20-second rolling window**.

**Position error subplot** — Euclidean distance (m) of each source from GT:
- Orange line: wheel odometry instantaneous error
- Green line: EKF local instantaneous error
- Dashed lines: RMSE over the visible window for each source

**Heading error subplot** — yaw difference (°) from GT:
- Orange line: wheel odometry yaw error
- Green line: EKF local yaw error
- Dashed ±bands: RMSE envelope for each source

The RMSE is computed over the **visible 20-second window only**, so it reflects current filter performance rather than the entire session history.

Parameters:

| Parameter | Default | Description |
|---|---|---|
| `robot_name` | `husky` | Model name in `/gazebo/model_states` |
| `rate` | `30.0` | Refresh rate in Hz |

---

## How to build

```bash
cd ~/bot_ws
colcon build --packages-select husky_description husky_bringup husky_plotter
source install/setup.bash
```

Or build everything at once:

```bash
colcon build && source install/setup.bash
```

---

## How to run

### 1. Start the full simulation

```bash
ros2 launch husky_bringup sim.launch.py
```

This starts Gazebo, spawns the Husky, and brings up the local EKF. The robot will sit still until you send commands on `/cmd_vel`.

### 2. Drive the robot (keyboard teleop)

In a new terminal:

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

### 3. View live localization paths

In a new terminal:

```bash
ros2 launch husky_plotter path_plot.launch.py
```

Optional arguments:

```bash
ros2 launch husky_plotter path_plot.launch.py size:=40.0 rate:=60.0
```

### 4. View live localization errors

In a new terminal:

```bash
ros2 launch husky_plotter error_plot.launch.py
```

---

## Minimal sim (URDF debugging only)

If you only want to check the URDF in Gazebo without the EKF:

```bash
ros2 launch husky_description launch_sim.launch.py
```

Note: without `husky_bringup`'s world file, `/gazebo/model_states` will not be published and the plotters will have no ground truth.

---

## Dependencies

| Package | Used by |
|---|---|
| `robot_state_publisher` | `husky_description` |
| `joint_state_publisher` | `husky_description` |
| `gazebo_ros` | `husky_bringup` |
| `robot_localization` | `husky_bringup` |
| `rclpy`, `nav_msgs`, `gazebo_msgs` | `husky_plotter` |
| `python3-pyqtgraph` | `husky_plotter` |
