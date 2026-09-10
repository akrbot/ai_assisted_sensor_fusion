# `aiasf_dataset` — Bag-to-CSV Exporter for the Reliability Model

Turns one recorded rosbag into one training-ready CSV of windowed sensor
features + error-derived reliability labels, for the adaptive-R reliability
model described in `PROJECT_PLAN.md` (§9/§10). This is Phase 1's dataset
pipeline — there is no automated scenario runner yet, so bags are recorded
**manually**: drive the robot, optionally inject a fault, stop, export.

---

## 1. What gets built, in one sentence each

- **`kalmanfilters`** (already modified) now remembers the innovation/S/NIS
  of every EKF update instead of discarding them — this package reads that
  in-process, offline, by replaying the EKF against your bag.
- **`aiasf_dataset`** (this package) reads a bag, computes ground-truth-based
  error labels, builds windowed features, and writes one CSV + a manifest
  describing which columns are which.

---

## 2. Build

```bash
cd ~/works/tests/mtech/ros2_ws
colcon build --packages-select kalmanfilters husky_sensor_sim aiasf_dataset
source install/setup.bash
```

`aiasf_dataset` needs `pandas`. If it's not already on the machine:

```bash
python3 -m pip install --user "pandas<2"
```

Pin `<2` — a bare `pip install pandas` will pull `numpy>=1.22`, which
**upgrades the system numpy out from under every other ROS Python package**
in this workspace (`kalmanfilters` included) and can break compiled
extensions like `cv_bridge`/`tf_transformations` that link against numpy's
C API. `pandas<2` is satisfied by the existing numpy — verify with:

```bash
python3 -c "import numpy, pandas; print(numpy.__version__, pandas.__version__)"
# should print the numpy version you already had, unchanged
```

---

## 3. Recording a bag

### 3.1 Launch the sim + fault injectors + custom EKF

```bash
# Custom EKF drives TF (recommended for a clean recording):
ros2 launch husky_bringup sim_custom_ekf.launch.py

# or side-by-side with robot_localization, if you want to compare later:
ros2 launch husky_bringup compare_ekf.launch.py
```

This already starts the wheel/IMU/GPS fault injectors (`noisy_wheel_odom`,
`imu_fault_injector`, `gps_fault_injector`) — see
`husky_bringup/launch/sim.launch.py`, which both of the launch files above
include. It does **not** start the fault dashboard, so:

```bash
ros2 launch husky_sensor_sim fault_web.launch.py
# open http://localhost:8080 — this is also what now publishes /fault_state
```

### 3.2 Drive the robot

Joystick (if you have one):

```bash
ros2 launch husky_bringup joystick_teleop.launch.py
```

No joystick — keyboard teleop, remapped to the topic the sim's watchdog
expects:

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r /cmd_vel:=/cmd_vel_joy
```

### 3.3 What to record — and why each topic

| Topic | Type | Why it's needed |
|---|---|---|
| `/gazebo/model_states` | `gazebo_msgs/ModelStates` | **Ground truth.** Every label in the CSV is derived from this — no other topic can substitute. |
| `/wheel/odom_noisy` | `nav_msgs/Odometry` | Wheel odom as the model will actually see it (faulted). |
| `/imu/data_noisy` | `sensor_msgs/Imu` | IMU as the model will actually see it. |
| `/odometry/gps_noisy` | `nav_msgs/Odometry` | GPS, **only if exporting for the global EKF config** (`ekf_global.yaml`). Omit for a local-only run. |
| `/fault_state` | `std_msgs/String` | The ground-truth fault schedule (from `fault_web`) — used for evaluation/stratification labels, **not** fed to the model as a feature. Needs `fault_web.launch.py` running to exist. |

Everything else (clean sensor topics, EKF output topics, TF) is optional —
the exporter doesn't read them.

**`--use-sim-time` is required.** Every node in this sim runs with
`use_sim_time: True`, so sensor messages carry sim-time `header.stamp`s —
but `/gazebo/model_states` (`gazebo_msgs/ModelStates`) has **no header at
all**. Without `--use-sim-time`, `ros2 bag record` timestamps that
headerless topic using the recorder's own wall-clock time instead, leaving
it on a completely different time axis than every sensor topic. The
exporter aligns everything to ground truth by timestamp, so a bag recorded
without this flag silently yields **zero usable rows** (every measurement
looks like it's "outside the ground-truth time range").

**Local EKF recording** (wheel + IMU only):

```bash
ros2 bag record --use-sim-time /gazebo/model_states /wheel/odom_noisy /imu/data_noisy /fault_state \
    -o ~/bags/run001
```

**Global EKF recording** (adds GPS):

```bash
ros2 bag record --use-sim-time /gazebo/model_states /wheel/odom_noisy /imu/data_noisy \
    /odometry/gps_noisy /fault_state \
    -o ~/bags/run001
```

`--use-sim-time` also means recording won't start writing until the first
`/clock` message arrives — make sure Gazebo is already running (§3.1)
before you launch `ros2 bag record`.

Drive for at least **~10–15 seconds** — the exporter needs a full 4.0 s
window before it produces its first output row, so anything shorter than
~5 s yields an empty CSV. Inject a fault via the `fault_web` dashboard
partway through if you want a run with a labeled fault transition; leave
everything clean for a baseline run. `Ctrl+C` the `ros2 bag record` process
when done — that finalizes the bag.

---

## 4. Running the exporter

```bash
ros2 run aiasf_dataset export_bag_to_csv \
    --bag ~/bags/run001 \
    --out ~/datasets/run001.csv \
    --ekf-config src/aiasf/kalmanfilters/config/ekf_local.yaml \
    --robot-name husky
```

Use `ekf_global.yaml` instead if the bag includes `/odometry/gps_noisy`.
`--ekf-config` just needs to point at that YAML file — either the source
copy under `src/aiasf/kalmanfilters/config/` or the installed one under
`install/kalmanfilters/share/kalmanfilters/config/` works; it's read as
plain YAML, not loaded as ROS params.

| Flag | Default | Meaning |
|---|---|---|
| `--bag` | — | Path to the recorded bag directory. |
| `--out` | — | Output CSV path. A `<out>.manifest.json` is written alongside it. |
| `--ekf-config` | — | `ekf_local.yaml` or `ekf_global.yaml` — determines which sensors are exported and their fusion config. |
| `--robot-name` | `husky` | Model name to look up in `/gazebo/model_states`. |
| `--window-sec` | `4.0` | Sliding window length (seconds). |
| `--stride-ticks` | `10` | Output row every `stride_ticks / rate_hz` seconds (default: every 0.2 s). |
| `--rate-hz` | `50.0` | Common resampling rate for features. |

On success:

```
wrote 62 rows to ~/datasets/run001.csv (~/datasets/run001.csv.manifest.json)
```

---

## 5. Reading the output

One row per `(tick, sensor_id)` — `sensor_id` is `odom0` (wheel), `imu0`, or
`odom1` (GPS, global config only). The manifest groups every column:

- **`features`** — the actual model input: per-sensor-component windowed
  mean/var/min/max/range, jerk, stuck/gap flags, arrival rate, EKF
  innovation stats (`*_nu_mean`/`*_nu_var`, if present), plus cross-sensor
  consistency (`xcheck_odom_yawrate_minus_gyro_z_*`).
- **`labels`** — train on these:
  - `label_R_win_<sensor>_<component>` — the MSE-based windowed label per
    measured component (e.g. `label_R_win_wheel_vx`).
  - `label_R_win_<sensor>` — the combined, per-sensor scalar label
    (normalized and averaged across that sensor's components) — this is the
    target for the multi-head model described in `PROJECT_PLAN.md` §7A.2.
  - `w_label_*` — the corresponding reliability weight, `w ∈ [0.05, 1.0]`.
  - `label_R_inst_*` — the instantaneous (single-measurement) squared error, kept for reference.
- **`diagnostic`** — `diag_var_*`: plain `Var(residual)`, analysis-only.
  **Never train on these** — they go blind to a constant bias by
  construction (see `label_computation.py`'s docstring, or the earlier
  discussion in this project about why MSE and not variance is the label).
- **`excluded_analysis_only`** — `excluded_raw_cov_*`: the sensor's own
  self-reported covariance. Logged for comparison, but this is exactly the
  "cheat" input the model must never see — don't put it in a feature set.
- **`fault_state`** — `fault_<injector>_<param>` columns, for stratifying
  evaluation by fault type/magnitude. Not a training feature.
- **`identifiers`** — `tick`, `stamp`, `sensor_id`.

**Before training on multiple runs**, pivot on `sensor_id` if you need one
row per tick with all sensors side by side — the exporter deliberately keeps
one-row-per-sensor here; combining runs and reshaping is the (not yet built)
dataset-assembler stage.

---

## 6. Sanity-checking a new run

Quick checks worth doing on any new CSV before trusting it:

1. No rows before ~4 seconds into the recording (window fill-in — expected).
2. If you injected a fault, `fault_<injector>_<param>__active` should flip
   to `True` at the row nearest the injection time, and the corresponding
   `label_R_win_<sensor>_<component>` should visibly rise afterward.
3. `diag_var_*` should stay flat/near-zero through a **sustained** bias even
   while `label_R_win_*` for the same component keeps rising — if you see
   the opposite, something upstream is wrong.
4. `excluded_raw_cov_*` columns should be present in the CSV but **absent**
   from the manifest's `features` list.

---

## 7. Known limitations (by design, for now)

- **No scenario runner** — bags are recorded by hand. Automating drive
  patterns + timed fault schedules + bag recording is future work.
  Planned as `aiasf_scenarios` in `MVP_EXECUTION_PLAN.md` §4 (T1–T4); note
  that `/fault_state` only exists while `fault_web` is running, so the runner
  must launch it.
- **No dataset assembler** — concatenating many run-CSVs into one
  train/test split (with whole-scenario leakage checks) isn't built yet.
  Planned as `assemble.py`/`splits.py`/`standardize.py` in this package,
  `MVP_EXECUTION_PLAN.md` §4 (T7). It does **not** gate data collection.
- **Cross-sensor consistency** currently only covers odom-yaw-rate vs
  gyro-z. Accel-vs-odom and odom-vs-GPS consistency checks are designed
  (see `PROJECT_PLAN.md` §2.4/§9.2) but not wired into the exporter yet.
- **Nominal-covariance ("honest mode") recording** and the **full
  compound-fault matrix** are explicitly deferred per `PROJECT_PLAN.md`
  §7A.4.
