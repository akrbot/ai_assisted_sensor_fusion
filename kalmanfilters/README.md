# `kalmanfilters` — Hand-Rolled EKF for Husky

A from-scratch, transparent reimplementation of `robot_localization`'s Extended
Kalman Filter for the Husky simulation. The goal is **understanding and
ownership**: by writing the filter ourselves we learn exactly how `robot_localization`
fuses sensors, and — more importantly — we get a filter whose measurement-noise
model **R** we can later make *adaptive* (the core idea in `PROJECT_PLAN.md`).

The state vector, config layout, and topics all mirror `robot_localization`, so
this package is a drop-in baseline you can compare against the stock filter.

---

## 1. Nodes

| Node | Frame (`world_frame`) | Subscribes | Publishes | Owns TF |
|------|-----------------------|-----------|-----------|---------|
| `ekf_local` | `odom` | `/wheel/odom`, `/imu/data` | `/odometry/ekf_local` | `odom → base_footprint` |
| `ekf_global` | `map` | `/wheel/odom`, `/imu/data`, `/odometry/gps_clean` | `/odometry/ekf_global` | `map → odom` |

- **`ekf_local`** — the *continuous* filter. Fuses wheel odometry (forward
  velocity + yaw rate) and IMU (yaw + yaw rate). Smooth and drift-free in the
  short term, but accumulates unbounded drift over time. Owns `odom → base_footprint`.
- **`ekf_global`** — the *absolute* filter. Fuses the same continuous sources
  **plus** absolute X-Y position from GPS, which bounds long-term drift. Per
  REP-105 it owns the `map → odom` transform, which it computes as
  `(map → base) · (odom → base)⁻¹` by looking up the local filter's
  `odom → base` from TF.

> **TF note:** because `ekf_global` needs `odom → base` from `ekf_local`, run
> **both nodes together** for a valid TF tree, or set `publish_tf: false` on one
> of them.

---

## 2. Architecture

The package is split so the filter math is independent of ROS — this makes the
core unit-testable without a simulator and reusable for the future adaptive
filter.

| File | Responsibility |
|------|----------------|
| `kalmanfilters/ekf_core.py` | Pure-NumPy 15-state EKF. `predict()`, `update()`, `seed()`. No ROS. |
| `kalmanfilters/ros_helpers.py` | Convert ROS messages ↔ `(z, H, R)`; quaternion ↔ euler. |
| `kalmanfilters/ekf_node_base.py` | Shared node: param loading, predict timer, publish, TF. |
| `kalmanfilters/ekf_local_node.py` | Local node — declares which sensors it fuses. |
| `kalmanfilters/ekf_global_node.py` | Global node — adds GPS + `map → odom` TF. |

### State vector (15 states, robot_localization order)

```
index:  0  1  2   3     4      5    6   7   8    9      10      11     12  13  14
state: [x, y, z, roll, pitch, yaw, vx, vy, vz, vroll, vpitch, vyaw, ax, ay, az]
```

In `two_d_mode` the out-of-plane states (`z, roll, pitch, vz, vroll, vpitch, az`)
are constrained to zero.

### The filter loop

1. **Predict** (on a fixed-rate timer at `frequency` Hz): advance the state with
   a constant-acceleration kinematic model and grow the covariance
   `P = F·P·Fᵀ + Q·dt`. `F` is the (numerical) Jacobian of the motion model.
2. **Update** (on each sensor message): correct the state with the standard
   Kalman gain `K = P·Hᵀ·(H·P·Hᵀ + R)⁻¹`, using Joseph-form covariance update
   for numerical stability. An optional Mahalanobis (NIS) gate rejects outliers.

---

## 3. Launching

```bash
# Both filters (default)
ros2 launch kalmanfilters ekf.launch.py

# Only one of them
ros2 launch kalmanfilters ekf.launch.py use_global:=false   # local only
ros2 launch kalmanfilters ekf.launch.py use_local:=false    # global only
```

Each node loads its YAML from `config/` and runs with `use_sim_time: true`.

Run a single node manually (useful for tuning one filter):

```bash
ros2 run kalmanfilters ekf_local \
  --ros-args --params-file install/kalmanfilters/share/kalmanfilters/config/ekf_local.yaml
```

Inspect the output:

```bash
ros2 topic echo /odometry/ekf_local
ros2 topic hz   /odometry/ekf_global
```

### Running inside the full simulation (`husky_bringup`)

Two launch files in `husky_bringup` wire this package into the sim:

```bash
# Custom EKF ONLY — disables robot_localization; the custom nodes own TF.
ros2 launch husky_bringup sim_custom_ekf.launch.py
ros2 launch husky_bringup sim_custom_ekf.launch.py plot:=true

# Side-by-side — robot_localization (owns TF) + custom (topics only).
ros2 launch husky_bringup compare_ekf.launch.py
ros2 launch husky_bringup compare_ekf.launch.py plot:=true
```

`plot:=true` also starts the path + error plotters, which overlay the custom
estimates (`/odometry/ekf_local`, `/odometry/ekf_global`) against the
robot_localization filters and Gazebo ground truth. The `compare` launch passes
`use_robot_localization:=true` to `sim.launch.py` and runs the custom nodes with
`publish_tf:=false`; the custom-only launch passes `false` so the custom nodes
own `odom→base_footprint` and `map→odom`.

---

## 4. Configuration

Configs live in `config/ekf_local.yaml` and `config/ekf_global.yaml`. They use
the **same format as `robot_localization`**, so values port directly to/from the
yamls in `husky_bringup`.

### Timing / frames

| Param | Meaning |
|-------|---------|
| `frequency` | Predict + publish rate (Hz). |
| `sensor_timeout` | Max age before a sensor is considered stale. |
| `two_d_mode` | Constrain the filter to the plane. |
| `publish_tf` | Whether the node broadcasts its TF. |
| `map_frame` / `odom_frame` / `base_link_frame` | REP-105 frame names. |
| `world_frame` | `odom` for the local filter, `map` for the global filter. |
| `output_topic` | Where the fused `nav_msgs/Odometry` is published. |

### Sensor selection (builds the **H** matrix)

Each sensor has a topic and a **15-element boolean** `*_config` array using the
state order above. `true` means "fuse this component from this sensor."

```yaml
odom0: /wheel/odom
odom0_config: [false, false, false,    # x, y, z
               false, false, false,    # roll, pitch, yaw
               true,  false, false,    # vx, vy, vz      ← fuse forward velocity
               false, false, true,     # vroll,vpitch,vyaw ← fuse yaw rate
               false, false, false]    # ax, ay, az
```

| Filter | Sources |
|--------|---------|
| `ekf_local` | `odom0` (wheel: vx, vyaw), `imu0` (yaw, vyaw) |
| `ekf_global` | `odom0` (wheel), `imu0` (IMU), `odom1` (GPS: x, y — seeds the origin) |

### Tuning matrices — **this is the main knob**

| Param | Symbol | Effect |
|-------|--------|--------|
| `process_noise_covariance` (15×15) | **Q** | Model/process noise. **Higher Q → trust the motion model less → lean more on measurements** (faster, noisier). Lower Q → smoother, slower to react. |
| `initial_estimate_covariance` (15×15) | **P₀** | Startup uncertainty. The global filter uses large `x`/`y` values (≈1.0) because GPS sets the absolute origin; the local filter starts confident (≈1e-3). |
| message covariance + `default_*_cov` | **R** | Measurement noise, taken from each message's covariance fields, with the `default_*_cov` params as fallbacks when a message ships zeros. |

> Both Q and P₀ are flattened **row-major 15×15** matrices (225 values). Only the
> diagonal is typically non-zero.

### Outlier rejection

| Param | Meaning |
|-------|---------|
| `mahalanobis_threshold` | If `> 0`, reject any measurement whose normalized innovation squared (NIS) exceeds `threshold²` (a chi-square gate). `0.0` disables gating. |

### Covariance fallbacks

`default_pose_cov`, `default_twist_cov`, `default_orient_cov`, `default_avel_cov`,
`default_accel_cov` — used per measurement component when the incoming message's
covariance entry is ≤ 0.

---

## 5. Tuning workflow

1. Start with `two_d_mode: true` and the provided Q/R.
2. If the estimate **lags** behind reality or feels sluggish → **increase Q**
   (or decrease R for the trusted sensor).
3. If the estimate is **jittery / noisy** → **decrease Q** (or increase R).
4. Watch the published covariance (`pose.covariance`) — it should stay bounded.
   Growing-without-bound covariance on a state means nothing is observing it.
5. Use `mahalanobis_threshold` to reject sensor spikes once the baseline is
   tuned (start loose, e.g. 5–7, then tighten).

---

## 6. Validating against `robot_localization`

The intended check before trusting this filter:

1. Run this package alongside the stock `robot_localization` EKF in the same sim.
2. Overlay both outputs with `husky_plotter`.
3. With identical configs, `/odometry/ekf_global` should track the stock filter's
   output. Once it matches, the reimplementation is correct — and only then start
   experimenting with adaptive **R**.

---

## 7. Tests

Pure-math unit tests (no ROS / no sim needed):

```bash
cd kalmanfilters
PYTHONPATH=$PWD python3 -m pytest test/test_ekf_core.py -q
```

Covers forward prediction, measurement pull, multi-step convergence, Mahalanobis
outlier rejection, and angle wrapping.

---

## 8. Build notes

Standard `ament_python` package:

```bash
cd ~/bot_ws
colcon build --packages-select kalmanfilters
source install/setup.bash
```

> `setup.cfg` points `install_scripts` at `lib/kalmanfilters` so `ros2 run` can
> find the executables — without it, console scripts land in `bin/` and
> `ros2 pkg executables` returns nothing.
