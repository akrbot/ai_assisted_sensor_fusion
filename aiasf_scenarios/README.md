# aiasf_scenarios — scripted, reproducible data collection

Replaces the manual collection workflow (launch the stack by hand, drive with
the joystick, click sliders in the fault dashboard, run `ros2 bag record` in
another terminal, export afterwards) with one resumable command.

`MVP_EXECUTION_PLAN.md` T2–T6. The reason it exists: `PROJECT_PLAN.md` §7A.4
needs ~40–60 runs with **fixed seeds and known fault schedules**, and
`RELIABILITY_MODEL_DESIGN.md` §4.3 needs a run-level split over held-out fault
types and magnitudes. Hand-teleop cannot give either.

---

## 1. Quick start

```bash
colcon build --packages-select aiasf_scenarios
source install/setup.bash

# See what would run — expands the matrix, validates every parameter name,
# starts no sim.
ros2 run aiasf_scenarios run_matrix --dry-run

# T5 pilot: 6 runs (~20 min)
ros2 run aiasf_scenarios run_matrix \
    --family wheel_bias --family imu_gyro_bias --motion figure8
ros2 run aiasf_scenarios check_pilot \
    --family wheel_bias --family imu_gyro_bias --motion figure8

# T6 full matrix: 54 runs (~3 h), then the 10 held-out compound runs
ros2 run aiasf_scenarios run_matrix
ros2 run aiasf_scenarios run_matrix --matrix \
    "$(ros2 pkg prefix aiasf_scenarios)/share/aiasf_scenarios/config/matrix_compound_heldout.yaml"
```

### Do the clean baselines and the R_base fit FIRST

Labels are a ratio to `R_base`, and an uncalibrated `R_base` makes them encode
how hard the robot is turning rather than how degraded the sensor is
(`MVP_EXECUTION_PLAN.md` §5.1–5.2). So before any faulted collection:

```bash
# 1. clean baselines — 4 runs, ~15 min
ros2 run aiasf_scenarios run_matrix --family clean

# 2. fit the motion-conditioned R_base from them, per EKF config
ros2 run aiasf_dataset calibrate_r_base \
    --csv '~/datasets/clean__*__ekf_local__int.csv' \
    --ekf-config "$(ros2 pkg prefix kalmanfilters)"/share/kalmanfilters/config/ekf_local.yaml \
    --model-out ~/datasets/r_base_model__ekf_local.json
```

`run_scenario` picks up `<dataset-root>/r_base_model__<ekf>.json` automatically
and says so in the run log when one is missing. The fit reports a clean-run
median label per component: **1.0 means calibrated.** Check it per motion too —
the `straight`-vs-`figure8` gap is the number that matters, and it should be
~1×, not the 1160× a per-category constant gives.

The clean runs are also load-bearing for T10's false-positive rate, so they are
not optional either way.

Bags land in `~/bags/<run_id>/`, CSVs in `~/datasets/`, and a JSON Lines run
log in `~/bags/run_log.jsonl` (`--bag-root` / `--dataset-root` to change).

**The pilot is a filtered subset of the full matrix, not a separate file.**
Seeds are derived from run identity, so the six pilot bags *are* rows of the
54-run matrix and T6 skips them as already recorded.

---

## 2. What one run does

`run_scenario.run_one`, in order:

1. `sim_custom_ekf.launch.py world_file:=… seed:=… gui:=false`, headless, in
   its own process group.
2. `fault_web.launch.py` — **required, not optional.** `fault_web.py:280` is
   the only publisher of `/fault_state` in the repo; without it every bag
   lands with an empty `fault_state` group, exactly like `run001`.
3. Readiness gates: `/clock` *advancing* (not merely non-zero — a paused
   Gazebo publishes a constant clock quite happily), all three injector
   parameter services up, `/gazebo/model_states` flowing.
4. `ros2 bag record --use-sim-time` on the five topics, then wait until it has
   actually subscribed to all of them.
5. `scenario_driver` — open-loop `/cmd_vel` from a pure function of sim time,
   fault parameters applied at scheduled sim times over `SetParameters`.
6. Teardown: SIGINT the **recorder first** and let it finalize, then the
   launches, then confirm `gzserver`/`gzclient` are gone.
7. Write `<bagdir>/scenario.json`, then export the bag to CSV.

`--use-sim-time` on the recorder is mandatory: `aiasf_dataset/README.md` §3.3
documents that `ModelStates` is headerless, so without it the exporter
silently yields zero rows.

Teardown order is not cosmetic either. Killing the launches first takes
`/clock` away from the recorder mid-write, and rosbag2 needs a clean SIGINT to
write `metadata.yaml`. A bag without `metadata.yaml` is unreadable.

### Export

Every bag is exported four ways: `{ekf_local, ekf_global} × {with, without
filter internals}`, named `<run_id>__<ekf>__<int|noint>.csv`. The Decision-2
pair is the plan's requirement; the local/global pair is what T9 trains
against. `--no-export` to collect bags only.

---

## 3. Motion patterns

Pure functions of elapsed sim seconds → `(v, ω)` (`motion.py`). Nothing reads
the clock, odometry or any feedback — closing the loop would make the motion
itself a function of the fault we are trying to measure.

| Pattern | After a 5 s idle |
|---|---|
| `straight` | 20 s cycle: accelerate → hold 0.6 m/s → decelerate → pause → reverse → pause. Zero yaw throughout, so odometry heading error comes only from left/right asymmetry. |
| `figure8` | `v = 0.5 m/s`, `ω = 0.8·sin(2πt/20)`. Sustained rotation is what makes gyro faults observable. |

The 5 s idle exists so the exporter's 4.0 s feature window is full before the
robot moves; a window straddling `t=0` lands in the dataset as a spurious
transient.

`sim.launch.py` does **not** start `cmd_vel_watchdog` (only
`joystick_teleop.launch.py` does), so nothing else will stop the robot — the
driver publishes its own final zero `Twist` before exiting.

---

## 4. The matrix file

`config/matrix_mvp.yaml` declares *families*, not runs: one parameter (or a
set moved together) swept over magnitudes, crossed with every motion pattern.

```yaml
- name: wheel_bias
  node: encoders            # 'encoders' | 'imu' | 'gps'
  params: [rear_left.bias]  # all set to the magnitude
  magnitudes: [0.05, 0.15, 0.4]
  extra_params: {}          # applied alongside every magnitude
```

54 runs: 4 clean + 3×(wheel bias/scale/noise) ×2 motions + wheel failure modes
+ 4 IMU families + IMU failure modes. Plus 10 eval-only compound runs in
`matrix_compound_heldout.yaml`, at magnitudes absent from the training grid.

Parameter names and value types are validated against
`husky_sensor_sim.fault_web.SCHEMA` at expansion time, so a typo fails in
`--dry-run` rather than 150 s into a run. This matters more than it looks: a
`SetParameters` call on an undeclared name does **not** raise — it returns
`successful=False` in a response nobody awaits, and the run completes looking
perfectly healthy while containing no fault.

Two traps the schema encodes:

- Encoder `failure_mode` is **per-wheel** (`rear_left.failure_mode`), unlike
  the IMU and GPS injectors where it is global.
- `intermittent_drop_prob` is inert unless `failure_mode` is `intermittent`,
  which is why `imu_intermittent` carries `extra_params`. Without it that
  family would record as six clean runs labeled as faulted.

---

## 5. `scenario.json` — the contract with the assembler (T7)

Written into every bag directory: `run_id`, `motion_pattern`, `fault_family`,
`fault_magnitude_level`, `fault_params`, `compound`, `seed`, `world_file`,
`duration_sec`, `git_sha`, `bag_message_counts`, and `applied_schedule`.

Use `applied_schedule` — **not** the `fault_*__active` CSV columns — as the
reference for detection latency. `fault_web` polls parameters at 1 Hz and
publishes at 5 Hz, so onset in `/fault_state` is quantized to roughly ±1 s
(measured: +0.49 s on the smoke run). Fine for stratification, too coarse for
latency.

---

## 6. Reproducibility — what the seed does and does not cover

`seed:=N` seeds each injector's process-global `random` at node init
(`husky_sensor_sim/seeding.py`, `FAULT_INJECTION.md` §9). It does **not** cover
Gazebo's own IMU/GPS sensor noise, which comes from Gazebo's internal RNG and
is reachable only via `gzserver --seed`.

So: the seed makes the injector's contribution reproducible and is worth
recording. The reproducible artifact of a collection run is **the recorded
bag**, not the ability to re-run the sim and get the same bytes. Do not claim
more than that in a writeup.

---

## 7. Failure handling

- **Resumable.** A row whose bag already has `metadata.yaml` is skipped. The
  full matrix is ~3 h; losing it to a crash on row 50 is not acceptable.
- A bag from a run that died before finalizing is moved to
  `<run_id>.partial-<timestamp>` rather than blocking the retry — rosbag2
  refuses to write into an existing directory.
- The run log is appended after every row, so `tail -f ~/bags/run_log.jsonl`
  is a live progress view that survives a `kill -9`.
- A rejected `SetParameters` fails the run. It is not a warning: the bag would
  not contain the fault the matrix says it contains.
- Per-run process output is kept under `~/bags/_logs/<run_id>/`
  (`sim.log`, `fault_web.log`, `recorder.log`, `spec.json`, `applied.json`).
- Surviving `gzserver`/`gzclient` are SIGKILLed after teardown
  (`--no-force-kill-gazebo` to disable). Matched by executable name, never by
  `pgrep -f`, which would also match any shell whose arguments mention
  gzserver.

---

## 8. Which motion makes a fault observable

Not every motion reveals every fault, and the difference is not subtle. Clean
wheel yaw-rate residual RMS is **0.0002 rad/s on `straight` and 0.3193 rad/s on
`figure8`** — the Husky is skid-steer, so turning slips all four wheels and the
wheel odometry is wrong by design during a turn. Measured effect on the same
`wheel_bias` magnitudes, after `R_base` calibration:

| vs clean | L1 (0.05) | L2 (0.15) | L3 (0.4) |
|---|---|---|---|
| `straight` | ×765 | ×4969 | ×41913 |
| `figure8` | ×0.98 | ×0.98 | ×0.96 |

On `figure8` the injected bias is *below* the slip error and partly cancels a
pre-existing systematic +0.089 rad/s yaw-rate error, so the label does not
move. `matrix_mvp.yaml` currently crosses every family with both motions, which
`PROJECT_PLAN.md` §7A.4 asks for; on this evidence the `figure8` wheel rows
carry no detectable fault signal. Decide the pairing before spending T6's three
hours — see `MVP_EXECUTION_PLAN.md` §5.3.

## 9. Tests

```bash
colcon test --packages-select aiasf_scenarios
```

30 tests, none needing a sim: motion determinism and continuity, spec
validation (unknown parameter, wrong type, an onset that could never fire),
and matrix expansion against the **shipped config files** — so a magnitude
edited into an invalid parameter name fails the test suite rather than the
third hour of a collection run.
