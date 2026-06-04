# Husky Simulation Workspace

ROS 2 simulation stack for the Clearpath Husky UGV. Three packages with clear separation of concerns: robot description, runtime bringup, and localization plotters.

---

## Package Overview

```
husky/
├── husky_description/   # URDF, meshes, Gazebo plugins — no runtime deps
├── husky_bringup/       # Launch files, EKF config, world file
├── husky_plotter/       # Real-time localization visualisation tools
└── husky_sensor_sim/    # Sensor fault injection — noisy wheel odometry & IMU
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
| `noisy_wheel_odom` | `husky_sensor_sim` | Custom 4-wheel odometry with per-encoder fault injection → `/wheel/odom_noisy` |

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
| `/wheel/odom` | `nav_msgs/Odometry` | `diff_drive` plugin | `ekf_node`, plotters |
| `/wheel/odom_noisy` | `nav_msgs/Odometry` | `noisy_wheel_odom` | plotters |
| `/imu/data` | `sensor_msgs/Imu` | `imu_plugin` | `ekf_node` |
| `/odometry/local` | `nav_msgs/Odometry` | `ekf_node` | plotters / nav |
| `/gazebo/model_states` | `gazebo_msgs/ModelStates` | `gazebo_ros_state` | plotters (ground truth) |
| `/robot_description` | `std_msgs/String` | `robot_state_publisher` | Gazebo spawner |

---

## husky_sensor_sim

**What it does:** Injects configurable faults into sensor readings to simulate real-world conditions — encoder noise, calibration drift, wiring faults, and complete encoder failures. Lets you study how each failure mode degrades position estimation, individually or in combination.

All fault parameters are **live-changeable at runtime** via `ros2 param set` — no node restart required.

### Key files

| File | Purpose |
|---|---|
| `husky_sensor_sim/encoder_model.py` | `EncoderFaultModel` — stateful per-encoder fault model |
| `husky_sensor_sim/noisy_wheel_odom.py` | ROS 2 node: reads `/joint_states`, applies faults, publishes `/wheel/odom_noisy` |
| `config/encoder_faults.yaml` | Default parameters (all faults OFF — clean passthrough) |
| `launch/noisy_odom.launch.py` | Standalone launch (the main `sim.launch.py` also starts this automatically) |

### How it works

The node bypasses the Gazebo diff-drive plugin and reads raw joint velocities from `/joint_states` for all four wheels. It applies an independent fault model to each encoder, then derives odometry using 4-wheel differential-drive kinematics with Runge-Kutta 2nd-order integration.

```
/joint_states ──► [fault model FL] ──┐
                  [fault model FR] ──┤
                  [fault model RL] ──┤──► kinematics ──► /wheel/odom_noisy
                  [fault model RR] ──┘
```

The published `twist.covariance` is computed by propagating each encoder's noise sigma through the kinematics — so when an encoder is failed the covariance spikes, and the EKF automatically down-weights the measurement.

### Fault types

Each of the four encoders (`front_left`, `front_right`, `rear_left`, `rear_right`) has its own independent set of fault parameters:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `<enc>.enabled` | bool | `true` | `false` = immediate dropout (quickest kill switch) |
| `<enc>.failure_mode` | string | `"none"` | `none` \| `dropout` \| `stuck` |
| `<enc>.noise_sigma` | double | `0.0` | Gaussian noise std-dev (rad/s) — normal sensor noise, temperature effects |
| `<enc>.bias` | double | `0.0` | Constant additive offset (rad/s) — miscalibration, worn gear |
| `<enc>.scale` | double | `1.0` | Multiplicative gain error — wrong wheel radius assumption, slippage |
| `<enc>.spike_enabled` | bool | `false` | Enable random transient spikes |
| `<enc>.spike_magnitude` | double | `5.0` | Spike amplitude (rad/s) — EMI, loose connector |
| `<enc>.spike_probability` | double | `0.05` | Probability of spike per update `[0, 1]` |

**Failure modes:**

| Mode | Behaviour | Real-world analogue |
|---|---|---|
| `none` | Continuous faults (noise/bias/scale/spikes) apply | Normal degraded operation |
| `dropout` | Encoder returns 0 at all times | Broken wire, total encoder death |
| `stuck` | Freezes at the reading it had when the mode was set | Seized bearing, firmware hang |

### Runtime fault injection examples

```bash
# Kill the rear-left encoder (broken wire)
ros2 param set /noisy_wheel_odom rear_left.failure_mode dropout

# Freeze front-left at its current reading (seized encoder)
ros2 param set /noisy_wheel_odom front_left.failure_mode stuck

# Add Gaussian noise to both right-side wheels (e.g. dirty bearings)
ros2 param set /noisy_wheel_odom front_right.noise_sigma 0.3
ros2 param set /noisy_wheel_odom rear_right.noise_sigma 0.3

# Simulate 5% wheel radius miscalibration on front-left
ros2 param set /noisy_wheel_odom front_left.scale 1.05

# Enable random spikes on rear-right (loose connector)
ros2 param set /noisy_wheel_odom rear_right.spike_enabled true
ros2 param set /noisy_wheel_odom rear_right.spike_magnitude 8.0

# Restore a killed encoder
ros2 param set /noisy_wheel_odom rear_left.failure_mode none

# Check the current fault state of all encoders
ros2 param dump /noisy_wheel_odom
```

### What each failure looks like in odometry

| Failure | Effect on position estimate |
|---|---|
| One encoder dropout | Robot appears to turn — that side's average drops to 50% of true speed |
| Opposite encoders dropout | Robot appears to spin in place |
| Bias on one side | Constant curvature even during straight-line motion |
| Scale error | Odometry and reality diverge proportionally to distance travelled |
| Spikes | Sudden position jumps; high covariance notified to EKF |
| Stuck encoder | Odometry velocity estimate drifts as soon as the actual wheel speed changes |

---

## husky_plotter

**What it does:** Real-time localization visualisation. Two independent PyQtGraph windows comparing wheel odometry and EKF output against Gazebo ground truth. Run alongside the simulation — they subscribe to live topics and need no extra setup.

### Nodes

#### `realtime_path_plotter`

Top-down XY position plot showing where the robot has been according to four sources simultaneously.

| Source | Topic | Colour | Style |
|---|---|---|---|
| Ground truth (Gazebo) | `/gazebo/model_states` | Blue | Solid, 12px dot |
| Wheel odometry (clean) | `/wheel/odom` | Orange | Dotted line |
| EKF local | `/odometry/local` | Green | Dashed line |
| Wheel odometry (noisy) | `/wheel/odom_noisy` | Red | Dotted line |

Parameters:

| Parameter | Default | Description |
|---|---|---|
| `robot_name` | `husky` | Model name in `/gazebo/model_states` |
| `noisy_odom_topic` | `/wheel/odom_noisy` | Topic for the noisy odometry source |
| `size` | `20.0` | Plot side length in metres (centred on origin) |
| `rate` | `30.0` | Refresh rate in Hz |

#### `realtime_error_plotter`

Two time-series subplots showing localization error of each source against ground truth, over a fixed **20-second rolling window**.

**Position error subplot** — Euclidean distance (m) of each source from GT:
- Orange line: clean wheel odometry instantaneous error
- Red line: noisy wheel odometry instantaneous error
- Green line: EKF local instantaneous error
- Dashed lines: RMSE over the visible window for each source

**Heading error subplot** — yaw difference (°) from GT:
- Orange line: clean wheel odometry yaw error
- Red line: noisy wheel odometry yaw error
- Green line: EKF local yaw error
- Dashed ±bands: RMSE envelope for each source

The RMSE is computed over the **visible 20-second window only**, so it reflects current filter performance rather than the entire session history. The title bar shows live RMSE for all three sources.

Parameters:

| Parameter | Default | Description |
|---|---|---|
| `robot_name` | `husky` | Model name in `/gazebo/model_states` |
| `noisy_odom_topic` | `/wheel/odom_noisy` | Topic for the noisy odometry source |
| `rate` | `30.0` | Refresh rate in Hz |

---

## How to build

```bash
cd ~/bot_ws
colcon build --packages-select husky_description husky_bringup husky_plotter husky_sensor_sim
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

### 5. Inject encoder faults (fault simulation)

The `noisy_wheel_odom` node starts automatically with the simulation. By default all faults are off, so `/wheel/odom_noisy` will closely track `/wheel/odom`. Use `ros2 param set` to inject faults at any time:

```bash
# Kill rear-left encoder — observe the red trace in the plotter curve away from GT
ros2 param set /noisy_wheel_odom rear_left.failure_mode dropout

# Add noise to both right-side encoders
ros2 param set /noisy_wheel_odom front_right.noise_sigma 0.3
ros2 param set /noisy_wheel_odom rear_right.noise_sigma 0.3

# Restore everything
ros2 param set /noisy_wheel_odom rear_left.failure_mode none
ros2 param set /noisy_wheel_odom front_right.noise_sigma 0.0
ros2 param set /noisy_wheel_odom rear_right.noise_sigma 0.0

# Inspect current fault state
ros2 param dump /noisy_wheel_odom
```

The path and error plotters show the impact in real time (red = noisy odom). The error plotter title bar shows RMSE for clean odom, noisy odom, and EKF simultaneously.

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
| `rclpy`, `sensor_msgs`, `nav_msgs`, `rcl_interfaces` | `husky_sensor_sim` |
