# Fault Injection Guide — `husky_sensor_sim`

This package injects realistic sensor faults into the Husky simulation **at
runtime**, without restarting any node. Two independent fault injectors are
provided:

| Node | Subscribes | Publishes | Fault config |
|------|-----------|-----------|--------------|
| `noisy_wheel_odom` | `/joint_states` | `/wheel/odom_noisy` | `config/encoder_faults.yaml` |
| `imu_fault_injector` | `/imu/data` | `/imu/data_noisy` | `config/imu_faults.yaml` |
| `gps_fault_injector` | `/gps/fix` | `/gps/fix_noisy` | `config/gps_faults.yaml` |

All injectors start with **all faults OFF** — clean odometry / IMU / GPS
pass-through — so you can baseline first and then inject faults live.

All parameters are live-adjustable through `ros2 param set`. The
`add_on_set_parameters_callback` in each node applies the new value on the very
next sensor message; no relaunch is needed.

---

## 1. Launching the injectors

```bash
# Wheel-encoder fault injector → /wheel/odom_noisy
ros2 launch husky_sensor_sim noisy_odom.launch.py

# IMU fault injector → /imu/data_noisy
ros2 launch husky_sensor_sim imu_fault_injector.launch.py

# GPS fault injector → /gps/fix_noisy
ros2 launch husky_sensor_sim gps_fault_injector.launch.py
```

(All three are also started automatically by `husky_bringup sim.launch.py`.)

Each launch file loads the matching YAML from `config/` and forces
`use_sim_time: true` so timestamps follow Gazebo's clock. Each also takes a
`seed:=<n>` argument for reproducible fault noise — see Section 9.

You can confirm the nodes are up and inspect every tunable parameter with:

```bash
ros2 param list /noisy_wheel_odom
ros2 param list /imu_fault_injector
ros2 param get  /imu_fault_injector gyro_z.bias
```

---

## 2. Two ways to inject faults

### A. Live, while the simulation runs (recommended)

Use `ros2 param set` to toggle a fault mid-run and watch the effect on the
output topic immediately:

```bash
ros2 param set /noisy_wheel_odom rear_left.failure_mode dropout
ros2 param set /imu_fault_injector gyro_z.bias 0.01745
```

The node logs every change, e.g. `[encoder:rear_left] failure_mode = 'dropout'`.

### B. Preset at launch (reproducible experiments)

Edit `config/encoder_faults.yaml` or `config/imu_faults.yaml` so the fault is
active the moment the node starts. Rebuild/reinstall the package (or
`colcon build --symlink-install` once) and relaunch. This is the right approach
for repeatable, scripted runs.

---

## 3. Wheel-encoder faults (`/noisy_wheel_odom`)

Each of the four encoders — `front_left`, `front_right`, `rear_left`,
`rear_right` — has an independent fault model. Parameter form:

```
ros2 param set /noisy_wheel_odom <encoder>.<param> <value>
```

| Parameter | Type | Meaning |
|-----------|------|---------|
| `enabled` | bool | `false` = immediate hard dropout (master kill switch) |
| `noise_sigma` | float | Gaussian noise std-dev (rad/s) |
| `bias` | float | Constant additive offset (rad/s) |
| `scale` | float | Multiplicative gain error (`1.0` = perfect, `1.05` = +5%) |
| `spike_enabled` | bool | Enable random transient spikes |
| `spike_magnitude` | float | Spike amplitude (rad/s) |
| `spike_probability` | float | Per-update spike probability `[0,1]` |
| `failure_mode` | string | `none` \| `dropout` \| `stuck` |

**Application order** (when `failure_mode = none`):
`raw → scale → bias → Gaussian noise → spike → output`.

`dropout` forces the encoder output to `0`; `stuck` freezes it at the reading it
had the instant the mode was set. A failed/stuck encoder also inflates the
published `twist.covariance` (effective sigma 20 rad/s) so a downstream EKF
learns to distrust the measurement.

### Examples

```bash
# Total wire-break on the rear-left encoder
ros2 param set /noisy_wheel_odom rear_left.failure_mode dropout

# Dirty-bearing noise on both right wheels
ros2 param set /noisy_wheel_odom front_right.noise_sigma 0.3
ros2 param set /noisy_wheel_odom rear_right.noise_sigma 0.3

# 5% calibration scale error on the front-left wheel
ros2 param set /noisy_wheel_odom front_left.scale 1.05

# Freeze the rear-right encoder at its current reading
ros2 param set /noisy_wheel_odom rear_right.failure_mode stuck

# Transient spikes on the front-left encoder
ros2 param set /noisy_wheel_odom front_left.spike_enabled true
ros2 param set /noisy_wheel_odom front_left.spike_probability 0.05
ros2 param set /noisy_wheel_odom front_left.spike_magnitude 5.0

# Restore a previously killed encoder
ros2 param set /noisy_wheel_odom rear_left.failure_mode none
```

---

## 4. IMU faults (`/imu_fault_injector`)

The IMU injector has three layers: **global** failure modes, **per-axis**
faults (the six axes `gyro_x/y/z`, `accel_x/y/z`), and **per-sensor** faults
(`gyro`, `accel`).

### Global failure modes

```
ros2 param set /imu_fault_injector <param> <value>
```

| Parameter | Type | Meaning |
|-----------|------|---------|
| `enabled` | bool | `false` = immediate silent dropout (kill switch) |
| `failure_mode` | string | `none` \| `dropout` \| `stuck` \| `intermittent` |
| `intermittent_drop_prob` | float | Drop probability `[0,1]`, used only in `intermittent` mode |

- `dropout` — sensor stops publishing entirely (cable disconnect / power loss).
- `stuck` — last good reading is repeated indefinitely (UART timeout, firmware hang).
- `intermittent` — random message drops; tune with `intermittent_drop_prob`.

`dropout`, `stuck`, and `intermittent` all inflate the published covariances and
mark orientation invalid (`orientation_covariance[0] = -1`) so an EKF knows to
reject the data.

### Per-axis faults (`gyro_x/y/z`, `accel_x/y/z`)

```
ros2 param set /imu_fault_injector <axis>.<param> <value>
```

| Parameter | Type | Meaning |
|-----------|------|---------|
| `noise_sigma` | float | Gaussian noise std-dev (rad/s gyro, m/s² accel) |
| `bias` | float | Constant additive offset |
| `scale` | float | Multiplicative gain error (`1.0` = perfect) |
| `drift_rate` | float | Bias accumulation per second (temperature/bias drift) |
| `dead` | bool | Force axis output to `0` permanently (open ADC channel) |

Application order per axis:
`raw → scale → static bias → accumulated drift → Gaussian noise → output`.

### Per-sensor faults (`gyro`, `accel`)

```
ros2 param set /imu_fault_injector <sensor>.<param> <value>
```

| Parameter | Type | Meaning |
|-----------|------|---------|
| `spike_enabled` | bool | Enable random transient spikes (one offset hits all 3 axes) |
| `spike_magnitude` | float | Spike amplitude (rad/s gyro, m/s² accel) |
| `spike_probability` | float | Per-update spike probability `[0,1]` |
| `saturation_enabled` | bool | Clip output at `±saturation_limit` |
| `saturation_limit` | float | ADC full-scale (gyro `34.9` rad/s, accel `156.9` m/s²) |

### Examples

```bash
# Full IMU dropout (cable pull)
ros2 param set /imu_fault_injector failure_mode dropout

# Firmware freeze (UART watchdog timeout)
ros2 param set /imu_fault_injector failure_mode stuck

# 30% packet loss (flaky USB)
ros2 param set /imu_fault_injector failure_mode intermittent
ros2 param set /imu_fault_injector intermittent_drop_prob 0.3

# Heading drift: 1 deg/s constant gyro-Z bias
ros2 param set /imu_fault_injector gyro_z.bias 0.01745

# Temperature-induced gyro-Z drift (0.5 deg/s per second)
ros2 param set /imu_fault_injector gyro_z.drift_rate 0.00873

# Kill the yaw-rate axis only (single-axis MEMS failure)
ros2 param set /imu_fault_injector gyro_z.dead true

# Vibration noise across all gyro axes
ros2 param set /imu_fault_injector gyro_x.noise_sigma 0.05
ros2 param set /imu_fault_injector gyro_y.noise_sigma 0.05
ros2 param set /imu_fault_injector gyro_z.noise_sigma 0.05

# Accelerometer shock spikes (rough terrain)
ros2 param set /imu_fault_injector accel.spike_enabled true
ros2 param set /imu_fault_injector accel.spike_magnitude 9.8
ros2 param set /imu_fault_injector accel.spike_probability 0.05

# Restore clean operation
ros2 param set /imu_fault_injector failure_mode none
```

---

## 5. GPS faults (`/gps_fault_injector`)

Subscribes `/gps/fix` (`sensor_msgs/NavSatFix` from the Gazebo GPS sensor) and
republishes `/gps/fix_noisy`. The `gps_odom` nodes then project both fixes to a
local X-Y `nav_msgs/Odometry` (`/odometry/gps_clean`, `/odometry/gps_noisy`)
that the global EKFs fuse as an absolute position source.

All per-axis faults are expressed in **metres** (the node converts metric
offsets to degrees of latitude/longitude internally).

### Global failure modes

| Parameter | Type | Meaning |
|-----------|------|---------|
| `enabled` | bool | `false` = immediate silent dropout (kill switch) |
| `failure_mode` | string | `none` \| `dropout` \| `stuck` \| `intermittent` |
| `intermittent_drop_prob` | float | Fix-drop probability `[0,1]`, used only in `intermittent` mode |

### Per-axis faults (`latitude`, `longitude`, `altitude` — metres)

| Parameter | Type | Meaning |
|-----------|------|---------|
| `noise_sigma` | float | Gaussian noise std-dev (m) |
| `bias` | float | Constant offset (m) — ionospheric / multipath standing error |
| `drift_rate` | float | Bias accumulation per second (m/s) — loss of differential correction |
| `dead` | bool | Freeze the axis at its last value (stuck channel) |

### Horizontal multipath / jump faults (`horizontal`)

| Parameter | Type | Meaning |
|-----------|------|---------|
| `spike_enabled` | bool | Enable transient multipath spikes (random horizontal direction) |
| `spike_magnitude` | float | Spike amplitude (m) |
| `spike_probability` | float | Per-fix spike probability `[0,1]` |
| `jump_enabled` | bool | Enable a sudden sustained position jump (RTK loss / datum shift) |
| `jump_magnitude` | float | Jump amplitude (m) |
| `jump_probability` | float | Per-fix probability of drawing a new jump (`0` = single persistent jump) |

### Examples

```bash
# Antenna unplugged (full dropout)
ros2 param set /gps_fault_injector failure_mode dropout

# 5 m eastward standing bias
ros2 param set /gps_fault_injector longitude.bias 5.0

# Position drift at 0.2 m/s (loss of differential correction)
ros2 param set /gps_fault_injector latitude.drift_rate 0.2

# Urban-canyon multipath
ros2 param set /gps_fault_injector horizontal.spike_enabled true
ros2 param set /gps_fault_injector horizontal.spike_probability 0.1
ros2 param set /gps_fault_injector horizontal.spike_magnitude 15.0

# 20 m jump (RTK fix lost)
ros2 param set /gps_fault_injector horizontal.jump_enabled true
ros2 param set /gps_fault_injector horizontal.jump_magnitude 20.0

# 30% fix loss (urban canyon)
ros2 param set /gps_fault_injector failure_mode intermittent
ros2 param set /gps_fault_injector intermittent_drop_prob 0.3

# Restore clean operation
ros2 param set /gps_fault_injector failure_mode none
```

---

## 6. Observing the effect

Compare the clean source topic against the faulted output:

```bash
# Encoder odometry
ros2 topic echo /wheel/odom        # clean (Gazebo diff-drive)
ros2 topic echo /wheel/odom_noisy  # faulted

# IMU
ros2 topic echo /imu/data          # clean
ros2 topic echo /imu/data_noisy    # faulted

# GPS
ros2 topic echo /gps/fix           # clean
ros2 topic echo /gps/fix_noisy     # faulted
```

Watch the `twist.covariance` (encoder) or `*_covariance` fields (IMU) inflate
when a hard failure is active — that is the signal a downstream EKF uses to
down-weight or reject the measurement.

---

## 7. Typical experiment workflow

1. Launch the simulation, then both fault injectors.
2. Record a clean baseline (`ros2 bag record`) for a reference trajectory.
3. Inject one fault live with `ros2 param set` and record the run.
4. Compare the faulted estimate against ground truth / the clean baseline.
5. Reset with `failure_mode none` (and zero the relevant params) before the
   next case, or relaunch for a clean slate.

> Tip: for fully reproducible runs, encode the fault in the YAML config
> (Section 2B) instead of setting it live, so every launch reproduces the same
> scenario — and set a `seed` (Section 9), or the *magnitude* will repeat but
> the noise realization will not.

---

## 8. Web dashboard (no more raw `ros2 param set`)

For a friendlier way to toggle faults and *see which are active*, run the
`fault_web` node and open a browser:

```bash
ros2 launch husky_sensor_sim fault_web.launch.py        # default http://localhost:8080
ros2 launch husky_sensor_sim fault_web.launch.py port:=9000
```

It talks to the three injector nodes over the standard parameter services — no
rosbridge, no extra dependencies — and serves a single self-contained page:

- **Tabs** for Encoders / IMU / GPS; a red dot marks a sensor with active faults.
- **`failure_mode`** is a radio group (mutually exclusive); the encoder tab omits
  `intermittent` since the encoder model doesn't support it.
- **Switches** for booleans (`enabled`, `dead`, `spike_enabled`, …) and number
  inputs for floats (apply on Enter / blur).
- **Constraint-aware UI**: continuous distortions grey out with a reason when a
  hard `failure_mode` (dropout / stuck) or `enabled=off` overrides them, and
  `intermittent_drop_prob` greys out unless the mode is `intermittent`.
- A persistent **Active faults** banner lists every non-clean knob across all
  three sensors.
- **Reset this sensor** / **Reset ALL** return knobs to their clean defaults.

> The dashboard only reads/writes parameters, so it works against whichever
> injectors are running; an injector that isn't up shows its tab as *offline*.
> Caveat: resetting a drift rate to 0 stops further drift but the already
> accumulated bias clears only when the injector node restarts.

> **Non-technical user?** See [`WEB_DASHBOARD_GUIDE.md`](WEB_DASHBOARD_GUIDE.md)
> — a plain-language manual for the dashboard that explains, in everyday terms,
> what each fault simulates and what it does to the robot's position estimate.

---

## 9. Reproducible runs — the `seed` parameter

All three injectors draw their noise, spikes and dropped messages from Python's
process-global `random`, which is seeded from OS entropy at startup. Each node
takes a `seed` parameter to make that stream deterministic:

```bash
# One injector
ros2 launch husky_sensor_sim imu_fault_injector.launch.py seed:=42

# All three at once, headless (the whole sim stack)
ros2 launch husky_bringup sim.launch.py seed:=42 gui:=false
```

`seed: -1` (the default) leaves `random` unseeded — the historical behaviour,
so interactive and dashboard use is unchanged.

**`seed` is startup-only.** Unlike every other parameter here, a runtime
`ros2 param set … seed` is *rejected*, not applied:

```
$ ros2 param set /noisy_wheel_odom seed 99
Setting parameter failed: seed is applied at startup only; relaunch the node to change it
```

Reseeding mid-run would splice two streams together, leaving the run
reproducible under neither seed. Rejecting keeps the value in the parameter
store equal to the value actually applied — which matters, because that value
gets recorded into run manifests.

### What the seed does and does not cover

| Covered | Not covered |
|---|---|
| `noise_sigma` on any encoder / IMU axis / GPS axis | Gazebo's own IMU and GPS sensor noise (`husky_description/urdf/imu.xacro`) — that comes from Gazebo's internal RNG, reachable only via `gzserver --seed` |
| `spike_*` (whether a spike fires, and its sign/direction) | Message arrival counts and ordering, which set the position in the RNG stream |
| `intermittent_drop_prob` message drops | |
| GPS `horizontal.jump_probability` | |

`bias`, `scale`, `drift_rate`, `dead`, and `failure_mode = dropout`/`stuck`
draw no randomness at all — those faults reproduce exactly whether seeded or
not.

So a seed makes the injectors' contribution deterministic and gives you a value
worth recording. It does **not** give bit-exact replay of a whole simulation
run. The reproducible artifact of a data-collection run remains the recorded
bag. See `husky_sensor_sim/seeding.py` for the full rationale, and
`MVP_EXECUTION_PLAN.md` §4 (T1).
