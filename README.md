# Husky Simulation Workspace

ROS 2 simulation stack for the Clearpath Husky UGV, built as the testbed for
**AI-assisted adaptive sensor fusion** (see `PROJECT_PLAN.md`). The robot is
simulated in Gazebo with controllable sensor faults and ground truth, so we can
study how localization degrades under sensor failure and benchmark filters
against each other.

Five packages with clear separation of concerns:

```
husky/
├── husky_description/   # URDF, meshes, Gazebo plugins (wheel odom, IMU, GPS)
├── husky_bringup/       # Launch files, EKF configs, world file
├── husky_sensor_sim/    # Sensor fault injection (encoders, IMU, GPS) + web dashboard
├── kalmanfilters/       # Hand-rolled EKF (local + global) — own-the-filter baseline
└── husky_plotter/       # Real-time localization visualisation tools
```

| Package | One-line role | Deep-dive doc |
|---|---|---|
| `husky_description` | Physical robot + Gazebo sensor plugins | — |
| `husky_bringup` | Brings up the full system | — |
| `husky_sensor_sim` | Injects sensor faults at runtime | `husky_sensor_sim/FAULT_INJECTION.md` |
| `kalmanfilters` | Custom EKF whose **R** we can make adaptive | `kalmanfilters/README.md` |
| `husky_plotter` | Live path + error plots vs ground truth | — |

---

## Quick start

```bash
# Build
cd ~/bot_ws
colcon build && source install/setup.bash

# Full sim with the robot_localization EKF stack (default)
ros2 launch husky_bringup sim.launch.py

# Drive it (separate terminal)
ros2 run teleop_twist_keyboard teleop_twist_keyboard

# Inject faults from a browser (separate terminal)
ros2 launch husky_sensor_sim fault_web.launch.py   # http://localhost:8080

# Watch it (separate terminal)
ros2 launch husky_plotter path_plot.launch.py
ros2 launch husky_plotter error_plot.launch.py
```

To run the **custom** EKF stack instead of `robot_localization`, or to run both
side by side, see [Localization stacks](#localization-stacks-bringup-launch-files).

---

## Sensor & topic map

The sim publishes a clean and a faulted version of every sensor stream. Fault
injectors sit between the Gazebo sensors and the filters.

```
Gazebo diff-drive ──► /wheel/odom ──────────────────────────────► EKF (clean)
   /joint_states ──► noisy_wheel_odom ──► /wheel/odom_noisy ─────► EKF (noisy)

Gazebo IMU ──► /imu/data ───────────────────────────────────────► EKF (clean)
        /imu/data ──► imu_fault_injector ──► /imu/data_noisy ────► EKF (noisy)

Gazebo GPS ──► /gps/fix ──► gps_odom_clean ──► /odometry/gps_clean ► global EKF (clean)
        /gps/fix ──► gps_fault_injector ──► /gps/fix_noisy
                                  └► gps_odom_noisy ──► /odometry/gps_noisy ► global EKF (noisy)

Gazebo state plugin ──► /gazebo/model_states   (ground truth — label source)
```

| Topic | Type | Publisher |
|---|---|---|
| `/cmd_vel` | `geometry_msgs/Twist` | user / teleop |
| `/wheel/odom` | `nav_msgs/Odometry` | Gazebo diff-drive plugin |
| `/wheel/odom_noisy` | `nav_msgs/Odometry` | `noisy_wheel_odom` |
| `/imu/data` | `sensor_msgs/Imu` | Gazebo IMU plugin |
| `/imu/data_noisy` | `sensor_msgs/Imu` | `imu_fault_injector` |
| `/gps/fix` | `sensor_msgs/NavSatFix` | Gazebo GPS plugin |
| `/gps/fix_noisy` | `sensor_msgs/NavSatFix` | `gps_fault_injector` |
| `/odometry/gps_clean` / `/odometry/gps_noisy` | `nav_msgs/Odometry` | `gps_odom` (×2) |
| `/odometry/ekf_clean` / `/odometry/ekf_noisy` | `nav_msgs/Odometry` | RL local EKF (clean/noisy) |
| `/odometry/ekf_global_clean` / `/odometry/ekf_global_noisy` | `nav_msgs/Odometry` | RL global EKF (clean/noisy) |
| `/odometry/ekf_local` / `/odometry/ekf_global` | `nav_msgs/Odometry` | custom `kalmanfilters` EKF |
| `/gazebo/model_states` | `gazebo_msgs/ModelStates` | `gazebo_ros_state` (ground truth) |

---

## husky_description

Defines the physical robot — geometry, kinematics, sensors, and Gazebo plugins.
No runtime nodes live here.

### Key files

| File | Purpose |
|---|---|
| `urdf/husky.urdf.xacro` | Root URDF. Assembles base, wheels, decorations, IMU, GPS, plugins |
| `urdf/wheel.urdf.xacro` | Wheel link + joint macro (`husky_wheel`) |
| `urdf/decorations.urdf.xacro` | Top plate, bumpers, user rail visuals |
| `urdf/gazebo.control.xacro` | Diff-drive plugin — reads `/cmd_vel`, publishes `/wheel/odom` |
| `urdf/imu.xacro` | IMU link + Gazebo IMU sensor → `/imu/data` |
| `urdf/gps.xacro` | GPS link + Gazebo GPS sensor → `/gps/fix` |
| `urdf/accessories/` | Optional sensor mounts (LiDAR, RealSense, Hokuyo, arch) |
| `launch/rsp.launch.py` | Starts `robot_state_publisher` + `joint_state_publisher` |
| `launch/launch_sim.launch.py` | Minimal sim: RSP + Gazebo + spawn (no EKF) |

### Robot dimensions

| Property | Value | | Property | Value |
|---|---|---|---|---|
| Wheelbase | 0.512 m | | Wheel width | 0.1143 m |
| Track width | 0.555 m | | Robot mass | 46.034 kg |
| Wheel radius | 0.1651 m | | | |

### Gazebo sensor plugins

| Plugin | Publishes | Notes |
|---|---|---|
| `libgazebo_ros_diff_drive.so` | `/wheel/odom` (500 Hz) | Reads `/cmd_vel`; does **not** publish `odom→base_footprint` TF (the EKF does) |
| `libgazebo_ros_imu_sensor.so` | `/imu/data` (100 Hz) | Gyro σ=1e-3, accel σ=1e-2; orientation cov set explicitly |
| `libgazebo_ros_gps_sensor.so` | `/gps/fix` (10 Hz) | RTK-grade (≈0.1 m). World datum is ENU; see `husky_sensor_sim/GPS_ODOM_FRAME.md` for the 180° frame note |

---

## husky_bringup

Runtime assembly point: launch files, EKF configs, and the Gazebo world.

### Localization stacks (bringup launch files)

| Launch file | Localization stack | TF owner |
|---|---|---|
| `sim.launch.py` | **robot_localization** (4 EKFs: local+global × clean+noisy) | `ekf_clean` (odom→base), `ekf_global` (map→odom) |
| `sim_custom_ekf.launch.py` | **custom `kalmanfilters` only** (RL disabled) | `ekf_local` + `ekf_global` (custom) |
| `compare_ekf.launch.py` | **both**, side by side | RL clean owns TF; everything else `publish_tf:=false` |

```bash
ros2 launch husky_bringup sim.launch.py                        # RL stack (default)
ros2 launch husky_bringup sim.launch.py use_robot_localization:=false  # free TF for another stack
ros2 launch husky_bringup sim_custom_ekf.launch.py [plot:=true]        # custom EKF only
ros2 launch husky_bringup compare_ekf.launch.py [plot:=true]          # RL + custom together
```

`sim.launch.py` always starts Gazebo + the Husky + all three fault injectors +
the two `gps_odom` projectors. The robot_localization EKFs are conditional on
`use_robot_localization`. `plot:=true` (on the custom/compare launches) also
brings up the path + error plotters.

### What `sim.launch.py` starts

| Node(s) | Package | Role |
|---|---|---|
| `robot_state_publisher`, `joint_state_publisher` | `robot_state_publisher` / `joint_state_publisher` | URDF → `/robot_description` + TF, joint states |
| `gzserver` / `gzclient` + `spawn_entity.py` | `gazebo_ros` | Physics + GUI (loads `empty.world`), spawn Husky |
| `ekf_clean`, `ekf_noisy` | `robot_localization` | Local EKFs (odom frame) — clean / noisy inputs |
| `ekf_global`, `ekf_global_noisy` | `robot_localization` | Global EKFs (map frame, + GPS) — clean / noisy |
| `noisy_wheel_odom`, `imu_fault_injector`, `gps_fault_injector` | `husky_sensor_sim` | Fault injectors (all OFF by default) |
| `gps_odom_clean`, `gps_odom_noisy` | `husky_sensor_sim` | Project `/gps/fix*` → map-frame XY odometry |

### EKF configs

| File | Filter | Inputs | Frame |
|---|---|---|---|
| `config/ekf.yaml` | `ekf_clean` | `/wheel/odom`, `/imu/data` | odom |
| `config/ekf_noisy.yaml` | `ekf_noisy` | `/wheel/odom_noisy`, `/imu/data_noisy` | odom |
| `config/ekf_global.yaml` | `ekf_global` | clean wheel + IMU + `/odometry/gps_clean` | map |
| `config/ekf_global_noisy.yaml` | `ekf_global_noisy` | noisy wheel + IMU + `/odometry/gps_noisy` | map |

The **local** EKFs fuse wheel forward velocity (`vx`) + yaw rate (`vyaw`) and IMU
yaw + yaw rate; the **global** EKFs add absolute X-Y from GPS to bound drift.
IMU linear acceleration, IMU roll/pitch, and wheel lateral velocity are excluded
(`two_d_mode: true`). Output 50 Hz.

### TF tree

```
map
 └── odom                   ← global EKF (ekf_global / custom ekf_global)
      └── base_footprint     ← local EKF  (ekf_clean  / custom ekf_local)
           └── base_link     ← URDF (fixed joint)
                ├── imu_link
                ├── gps_link
                └── {front,rear}_{left,right}_wheel
```

### World

`worlds/empty.world` — ground plane + sun + `gazebo_ros_state` plugin (for
`/gazebo/model_states`) + ENU `spherical_coordinates` (the GPS datum).

---

## husky_sensor_sim

Injects configurable, **runtime-changeable** faults into all three sensor streams
to simulate real-world degradation — encoder noise/bias/scale/spikes/dropout/
stuck, IMU per-axis and global faults, and GPS noise/bias/drift/multipath/jumps.
The decisive asset for the AI project: we control faults *and* have ground truth,
so we can auto-generate a labelled dataset.

| Node | In → Out | Config |
|---|---|---|
| `noisy_wheel_odom` | `/joint_states` → `/wheel/odom_noisy` | `config/encoder_faults.yaml` |
| `imu_fault_injector` | `/imu/data` → `/imu/data_noisy` | `config/imu_faults.yaml` |
| `gps_fault_injector` | `/gps/fix` → `/gps/fix_noisy` | `config/gps_faults.yaml` |
| `gps_odom` (×2) | `/gps/fix{,_noisy}` → `/odometry/gps_{clean,noisy}` | launch params |
| `fault_web` | parameter services of the above | — (serves a web UI) |

All injectors start with **all faults OFF** (clean pass-through). Faults are
toggled live via `ros2 param set` or the web dashboard — no restart needed.

### Web dashboard (recommended)

```bash
ros2 launch husky_sensor_sim fault_web.launch.py        # http://localhost:8080
ros2 launch husky_sensor_sim fault_web.launch.py port:=9000
```

A self-contained page (no rosbridge, no extra deps) with tabs for
Encoders / IMU / GPS, switches and number inputs for every knob, a red dot on
sensors with active faults, constraint-aware greying-out (a continuous distortion
greys out when a hard `dropout`/`stuck` overrides it), an **Active faults**
banner, and per-sensor / global **Reset** buttons.

### Command-line fault injection

```bash
# Encoder: total wire-break on rear-left
ros2 param set /noisy_wheel_odom rear_left.failure_mode dropout

# IMU: 1 deg/s constant gyro-Z bias (heading drift)
ros2 param set /imu_fault_injector gyro_z.bias 0.01745

# GPS: urban-canyon multipath
ros2 param set /gps_fault_injector horizontal.spike_enabled true
ros2 param set /gps_fault_injector horizontal.spike_magnitude 15.0

# Restore
ros2 param set /noisy_wheel_odom rear_left.failure_mode none
```

For a plain-language, non-technical walkthrough of the dashboard (what each fault
simulates and what it does to the robot), see
**`husky_sensor_sim/WEB_DASHBOARD_GUIDE.md`**. The full fault catalogue (every
parameter, failure mode, and real-world analogue) is in
**`husky_sensor_sim/FAULT_INJECTION.md`**, and the GPS frame-alignment note is in
**`husky_sensor_sim/GPS_ODOM_FRAME.md`**.

---

## kalmanfilters

A from-scratch, transparent reimplementation of `robot_localization`'s 15-state
EKF (`ekf_local` in the odom frame, `ekf_global` in the map frame). Same state
vector, config layout, and topics as the stock filter, so it's a drop-in
baseline — but we own the measurement-noise model **R**, which is the knob the AI
project makes adaptive.

```bash
ros2 launch kalmanfilters ekf.launch.py                  # both filters
ros2 launch kalmanfilters ekf.launch.py use_global:=false # local only
```

Inside the full sim, use `sim_custom_ekf.launch.py` (custom only) or
`compare_ekf.launch.py` (against robot_localization). Full design, config, and
test docs in **`kalmanfilters/README.md`**.

---

## husky_plotter

Real-time localization visualisation — two independent PyQtGraph windows
comparing any selectable set of estimate sources against Gazebo ground truth.

| Node | Shows |
|---|---|
| `realtime_path_plotter` | Top-down XY path of every selected source vs GT |
| `realtime_error_plotter` | Position (m) + heading (°) error vs GT over a 20 s rolling window, with windowed RMSE |

Both take a `sources` list parameter so you can isolate signals (e.g. just GPS
odom vs GT while debugging frame alignment). Source keys:

```
wheel_clean  wheel_noisy        gps_clean   gps_noisy
ekf_lclean   ekf_lnoisy         ekf_gclean  ekf_gnoisy      (robot_localization)
ekf_lcustom  ekf_gcustom        (kalmanfilters)             ['all'] = everything
```

Ground truth is always drawn. Defaults and per-source topic overrides live in
`config/path_plot.yaml` and `config/error_plot.yaml` — edit those instead of
passing command-line args.

```bash
ros2 launch husky_plotter path_plot.launch.py
ros2 launch husky_plotter error_plot.launch.py
```

---

## How to build

```bash
cd ~/bot_ws
colcon build && source install/setup.bash
```

Or select packages:

```bash
colcon build --packages-select husky_description husky_bringup husky_plotter \
    husky_sensor_sim kalmanfilters
```

---

## Dependencies

| Package | Used by |
|---|---|
| `robot_state_publisher`, `joint_state_publisher` | `husky_description` |
| `gazebo_ros`, `robot_localization` | `husky_bringup` |
| `rclpy`, `sensor_msgs`, `nav_msgs`, `rcl_interfaces` | `husky_sensor_sim` |
| `rclpy`, `numpy` | `kalmanfilters` |
| `rclpy`, `nav_msgs`, `gazebo_msgs`, `python3-pyqtgraph` | `husky_plotter` |

---

## Minimal sim (URDF debugging only)

```bash
ros2 launch husky_description launch_sim.launch.py
```

Without `husky_bringup`'s world file, `/gazebo/model_states` is not published, so
the plotters have no ground truth.
</content>
</invoke>
