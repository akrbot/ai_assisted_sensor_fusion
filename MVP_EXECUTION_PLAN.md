# MVP Execution Plan — Collection → Assembler → MLP Baseline

> **Status:** Sequencing plan for `PROJECT_PLAN.md` Phase 1 (dataset generation)
> and Phase 2 (reliability model). The architecture is already frozen in
> `RELIABILITY_MODEL_DESIGN.md`; this document answers the *other* question —
> what order to build it in, what is genuinely parallel, and what is blocked on
> what. Every dependency claim below was checked against the tree, not assumed.
>
> **Last updated:** 2026-09-11

Related: `PROJECT_PLAN.md` §7A.4 (MVP data-collection scope), §6 (evaluation
protocol), Phase 1/Phase 2 checklists; `RELIABILITY_MODEL_DESIGN.md` §9 (build
order), §2.1 (the pivot), §4.3 (split discipline); `aiasf_dataset/README.md` §7
(the assembler), §8 (known limitations);
`husky_sensor_sim/FAULT_INJECTION.md` §8 (dashboard),
§9 (seeding).

---

## 1. Why this document exists

`RELIABILITY_MODEL_DESIGN.md` §9 gives a build order — settle Decision 1 →
dataset assembler → MLP baseline → offline eval → GRU. Decisions 1 and 2 are
both resolved (2026-09-10), so steps 2 and 3 are at the front of the queue.

The problem is upstream of both. The only bag that exists is `~/bags/run001`:
one ~52 s run with **no injected fault at all** (`fault_state` group empty,
because `fault_web` was not running). Everything §6 of the design doc measures
about the labels, and every item in its §8 "blocked on data", rests on that one
unrepresentative run.

`PROJECT_PLAN.md` §7A.4 calls for ~40–60 runs (2 motion patterns ×
single-fault-type × 3–4 magnitudes) plus ~10 held-out compound-fault runs,
produced by a **scripted, reproducible runner** — because §4.3 requires a
run-level split with fixed seeds and known fault schedules, which hand-teleop
cannot give.

Nothing in this repo could produce those runs when this plan was written. There
was no nav2, no waypoint follower, no drive-pattern script, and no
bag-recording automation anywhere in the tree; `PROJECT_PLAN.md` §10.5 and
`aiasf_dataset/README.md` both listed the scenario runner as not built.

**Resolved 2026-09-11 (T2–T4).** `aiasf_scenarios` now produces the matrix with
one resumable command — launch, drive, inject, record, tear down and export,
per run, unattended. Six pilot bags exist alongside `run001`, each with a
populated `fault_state` group and a `scenario.json`. What is *not* resolved is
whether the resulting labels are usable: see T5 and §5.

**Outcome this plan delivers:** a reproducible run matrix on disk, an assembled
train/val/test dataset with frozen standardization, and a trained MLP baseline
whose number the GRU (§7A.3) must beat.

---

## 2. The dependency graph

A natural reading of the build order is that data collection depends on the
dataset assembler. **It does not.** The per-run exporter
(`aiasf_dataset/aiasf_dataset/export_run.py`) already exists and its CSV schema
is frozen and documented (`RELIABILITY_MODEL_DESIGN.md` §2.1–2.3). The
assembler is a pure *consumer* of that schema. The two are parallel work; the
assembler needs only ≥2 exported CSVs to smoke-test, which the pilot (T5)
supplies.

What actually sits in front of collection is the **scenario runner**. It is
also the longest-lead item in the plan, because it is the only task whose output
cannot be produced faster by working harder — it needs ~2–3 hours of wall-clock
sim time to execute once built.

```
 T1 seeding ─┐
             ├─► T2 driver ─► T3 runner ─► T4 matrix ─► T5 PILOT ─► T6 full matrix ─┐
 (gui arg) ──┘                                             │                        │
                                                           │                        │
 T7 assembler DONE ───────────────────────────────────────►┤                       ├─► T9 TRAIN
      (needs only the frozen CSV schema)                   │                        │
                                                           │                        │
 T8 MLP + trainer DONE ────────────────────────────────────┘────────────────────────┘
      (needed only the resolved column list — a length, not data)
```

T5 is the convergence checkpoint: the first point where runner, exporter,
assembler and model code all touch the same bytes.

### 2.1 Board

| Ready now (no blockers) | Blocked on the lane above | Blocked on data |
|---|---|---|
| ~~**T1** injector seeding~~ DONE | ~~T3 runner~~ DONE | **T9** train MLP *(needs T6+T7+T8)* |
| ~~**T2** scenario driver node~~ DONE | ~~T4 matrix spec~~ DONE | T10 offline eval *(needs T9)* |
| ~~**T7** dataset assembler~~ DONE | **T5 pilot** — green on `straight`, gate 5 now green | |
| ~~**T8** MLP + trainer~~ DONE | **T6 full matrix** *(blocked on the §5.3 decision)* | |
| ~~**§5** `R_base` constant~~ RESOLVED (§5.2) | **§5.3** motion/fault pairing — a decision, not a task | |

Three lanes run concurrently. One person can interleave them because T6 is
mostly unattended sim time.

**Status 2026-09-11 (fourth pass):** T7 and T8 are both built and run against
the 16 bags on disk, so gate 5 is green and the whole
`run_matrix -> export -> assemble -> train` chain now executes end to end. The
collection lane (T1–T4) is built and exercised, and
the label normalization that blocked T5 is fixed (§5.2: motion-conditioned
`R_base`, clean-run motion gap 1160× → 1.1×). T5 now passes every gate on
`straight` with clean four-order magnitude separation, and fails on `figure8`
for a physical reason — skid-steer slip (§5.3). What stands between here and T6
is one design decision about which motion to pair with which fault family, not
more code. T8 is now done — it took its input width from T7's
`dataset_manifest.json` and landed at 41,986 parameters against §4's predicted
~42.0 k. **T6 is now the critical path**, and the §5.3 motion/fault pairing
decision is the only thing in front of it.

### 2.2 The one real coupling

There *is* a contract between the runner and the assembler, just not a
build-order dependency. `RELIABILITY_MODEL_DESIGN.md` §4.3 and
`PROJECT_PLAN.md` §6 demand a split that holds out **unseen fault types and
magnitudes**, which means the assembler needs per-run scenario metadata that
only the runner can emit. That contract (`scenario.json`, §4.3 below) must be
agreed before T5 — not before T2. It is written once and consumed by both sides.

---

## 3. Scope decisions

| Decision | Choice | Why |
|---|---|---|
| Sensor scope | Always record `/odometry/gps_noisy`; inject **wheel+IMU faults only** | Every bag stays exportable under both `ekf_local.yaml` (64-dim) and `ekf_global.yaml` (95-dim). Costs one extra recorded topic and zero extra runs, and keeps Phase 4 open without a re-collection. |
| Run isolation | **Relaunch the full stack per run** (~40–60 s overhead each) | `FAULT_INJECTION.md` §8: accumulated drift bias clears only on injector restart, and drift is a fault type in the matrix. Resetting in place risks silent cross-run contamination. |
| Collection order | **6-run pilot end-to-end first**, then the full matrix | No run with an injected fault has ever been exported, so the fault-state and onset-labeling paths are entirely unexercised. Cheaper to find that out over 6 runs than 54. |

---

## 4. Tasks

### T1 — Deterministic seeding — **DONE 2026-09-10**

All three fault models drew randomness from the **module-global, unseeded**
`random` (`encoder_model.py:61,63-64`; `imu_fault_model.py:38,73-74,131`;
`gps_fault_model.py:47,83-84,94-95,139`), which made §4.3's "fixed seeds,
reported" unachievable — there was no seed value anywhere to record.

Each injector is its own process, so seeding the process-global `random` once at
node init is sufficient and per-node independent; the fault model classes did not
need to carry their own `random.Random` instances. Default stays `-1` (unseeded),
so interactive and dashboard use is unchanged.

**As built.** A shared `husky_sensor_sim/seeding.py` carries `apply_seed` and
`seed_change_rejection`, called from all three injector `__init__`s (before any
subscription exists, so no callback can consume randomness ahead of the seed)
and from their `_on_param_change` handlers. `seed:=<n>` is threaded through
`sim.launch.py` and all three standalone injector launch files as an int-typed
`ParameterValue` — a bare `LaunchConfiguration` arrives as a string and fails
the int declaration. `gui:=false` added to `sim.launch.py` and forwarded to
`gazebo.launch.py`. Documented as `FAULT_INJECTION.md` §9; 5 regression tests in
`husky_sensor_sim/test/test_seeding.py`.

One decision not anticipated when this task was written: a runtime
`ros2 param set … seed` is **rejected**, not ignored. Ignoring it would leave
`ros2 param get seed` reporting a number that never seeded anything — actively
misleading, since that value gets copied into `scenario.json` (T3).

**Honest limit — document, do not fix.** The Gazebo IMU and GPS sensor plugins
add their *own* Gaussian noise (`husky_description/urdf/imu.xacro:44-93`),
seeded by Gazebo's internal RNG, reachable only via `gzserver --seed`. Record
the seed in `scenario.json` and state in the writeup that Gazebo-side sensor
noise is reproducible only if `gzserver --seed` is also threaded through. Treat
it as an uncontrolled variable otherwise, rather than claiming bit-exact
reproducibility we do not have.

### T2 — Scenario driver node — **DONE 2026-09-11**

New ament_python package `aiasf_scenarios`, mirroring `aiasf_dataset`'s layout
(`setup.py` + `resource/` + `package.xml` + `test/`). Console scripts:
`scenario_driver`, `run_scenario`, `run_matrix`.

`aiasf_scenarios/scenario_driver.py` — one node, `use_sim_time: true`, taking a
scenario spec path:

- **Motion patterns**, open-loop on `/cmd_vel`, parameterized by sim time only
  so they replay identically:
  - `straight` — 5 s idle (fills the 4.0 s window), then an
    accelerate/hold/decelerate/pause/reverse cycle at `v = 0.6 m/s`.
  - `figure8` — 5 s idle, then constant `v = 0.5 m/s` with
    `ω = A·sin(2πt/T)`, `A = 0.8 rad/s`, `T = 20 s`.
  - Publish straight to `/cmd_vel`. `sim.launch.py` does **not** start
    `cmd_vel_watchdog` — only `joystick_teleop.launch.py` does
    (`husky_bringup/CMakeLists.txt:17-19`) — so there is no watchdog in this
    path and the driver must publish its own final zero `Twist` before exiting.
- **Fault schedule** — a list of `{t, node, params}` applied at sim-time `t`
  via `rcl_interfaces/srv/SetParameters` clients on `/noisy_wheel_odom`,
  `/imu_fault_injector`, `/gps_fault_injector`. This is exactly the mechanism
  `fault_web` already uses (`fault_web.py:264-266`, `_drain_sets` at :322).
  Reuse the `SCHEMA`-shaped `{key: ros_node}` mapping from
  `fault_web.py:182-220` rather than re-deriving parameter names.
- Records the **actually applied** schedule with real sim timestamps, then
  exits after `duration_sec`, emitting that record for the runner.

When authoring fault specs, note that encoder `failure_mode` is **per-wheel**
(`rear_left.failure_mode`), unlike the IMU and GPS injectors where it is global
— a "wheel dropout" scenario has to name which wheels.

**As built.** `aiasf_scenarios/` created as planned. Motion patterns live in a
pure `motion.py` (elapsed sim seconds → `(v, ω)`, no clock, no feedback, no
RNG) so they are unit-testable without a sim; `straight` is an 8-segment,
20 s linear-interpolation cycle. Timers run on the node clock, which is the sim
clock under `use_sim_time`, so the motion is sampled at fixed *sim*-time
intervals rather than at whatever rate Gazebo happens to run.

`spec.py` validates every fault spec against `fault_web.SCHEMA` and coerces
values to the declared type. This turned out to matter more than "avoid a
typo": a `SetParameters` call on an undeclared name does **not** raise — it
returns `successful=False` in a response nobody awaits — and rcl rejects an
INTEGER assignment to a DOUBLE parameter, which is what YAML's `1` for a
`scale` of `1.0` produces. Either way the run completes looking perfectly
healthy while containing no fault. The driver now treats a rejected
`SetParameters` as a **failed run**, and refuses to start at all if
`use_sim_time` is false.

### T3 — Run orchestrator — **DONE 2026-09-11**

`aiasf_scenarios/run_scenario.py` — one run, start to finalized bag:

1. `ros2 launch husky_bringup sim_custom_ekf.launch.py world_file:=… seed:=… gui:=false`
   as a subprocess in its own process group.
2. `ros2 launch husky_sensor_sim fault_web.launch.py` — **required, not
   optional**: `fault_web.py:280` is the only publisher of `/fault_state` in
   the repo. Without it every bag lands with an empty `fault_state` group,
   exactly like `run001`.
3. Block on readiness: `/clock` advancing, all three injector `get_parameters`
   services up, first `/gazebo/model_states` seen.
4. `ros2 bag record --use-sim-time /gazebo/model_states /wheel/odom_noisy /imu/data_noisy /odometry/gps_noisy /fault_state -o <bagdir>`.
   `--use-sim-time` is mandatory — `aiasf_dataset/README.md` §3.3 documents that
   `ModelStates` is headerless, so without it the exporter silently yields zero
   rows.
5. Run `scenario_driver` with the spec; wait for exit.
6. SIGINT the recorder **first** and wait for finalize; then SIGINT the
   launches, `killpg`, and verify `gzserver`/`gzclient` are actually gone before
   returning.
7. Write `<bagdir>/scenario.json`.

`run_matrix.py` — iterate a matrix YAML, call `run_scenario` per row, skip runs
whose bag already exists (resumable), append to a run log, print a summary.

**As built,** with four corrections the plan did not anticipate:

1. **`sim_custom_ekf.launch.py` did not accept the arguments step 1 assumes.**
   It declared only `plot`, and hardcoded `use_robot_localization:=false`. T1
   added `seed:=`/`gui:=` to `sim.launch.py`, but a launch argument is not
   inherited by an including file's CLI, so `gui:=false` failed as an unknown
   argument. `world_file`, `gui` and `seed` are now declared there and
   forwarded to the include.
2. **Readiness uses a fresh ROS context per check** (`readiness.py`). A context
   reused across runs keeps the previous run's discovery graph, so the *dead*
   injectors of run N−1 still look reachable at the start of run N — the gate
   passes instantly and the driver writes parameters into nothing. The clock
   gate also requires two *increasing* samples, not merely a non-zero one: a
   paused Gazebo publishes a constant `/clock` quite happily.
3. **A fourth gate was needed** — wait until the recorder has actually
   subscribed to all five topics. `ros2 bag record` returning is not the same
   as it being attached, and the pre-onset segment is what T10's false-positive
   rate is measured on.
4. **`gzserver` detection must match the executable name, not the command
   line.** `pgrep -f 'gz(server|client)'` also matches any shell, editor or log
   tail whose arguments mention gzserver — observed live during development,
   where it matched the invoking shell. These PIDs get SIGKILLed on teardown,
   so a false positive kills a bystander. Now `pgrep -x`, with our own PID
   excluded.

Also as built, beyond the plan: `run_scenario` **exports each bag after
recording it**, four ways — `{ekf_local, ekf_global} × {with, without filter
internals}` — so T6 is genuinely one command and §6's "no manual step between
them" holds from `run_matrix` through to the CSVs. A bag from a run that died
before finalizing is moved aside as `<run_id>.partial-<timestamp>` rather than
blocking the retry, since rosbag2 refuses to write into an existing directory.

#### 4.3 `scenario.json` — the contract with T7

Minimum fields:

| Field | Purpose |
|---|---|
| `run_id` | The split unit. Never split below this. |
| `motion_pattern` | `straight` \| `figure8` |
| `fault_family` | `clean` \| `wheel_bias` \| `imu_drift` \| … — the stratification key |
| `fault_magnitude_level` | ordinal 0..3 — the held-out-magnitude key |
| `fault_params` | the literal parameter dict applied |
| `applied_schedule` | t_sim → params, **as actually executed** |
| `duration_sec`, `seed`, `world_file`, `git_sha` | reproducibility record |
| `compound` | bool — held-out compound set membership |

Use `applied_schedule` — **not** the `fault_*__active` CSV columns — as the
reference for detection-latency measurement. `fault_web` polls parameters at
1 Hz (`fault_web.py:282`) and publishes at 5 Hz, so fault onset in
`/fault_state` is quantized to roughly ±1 s. Fine for stratification, too coarse
for latency.

### T4 — Matrix specification — **DONE 2026-09-11**

`aiasf_scenarios/config/matrix_mvp.yaml`. Target ~54 runs, inside §7A.4's 40–60
band:

| Family | Levels | × motions | Runs |
|---|---|---|---|
| clean baseline | — (2 seeds) | 2 | 4 |
| wheel bias (`<w>.bias` 0.05 / 0.15 / 0.4 rad/s) | 3 | 2 | 6 |
| wheel scale (`<w>.scale` 1.05 / 1.15 / 1.3) | 3 | 2 | 6 |
| wheel noise (`<w>.noise_sigma` 0.1 / 0.3 / 0.8) | 3 | 2 | 6 |
| wheel stuck / dropout (`rear_left.failure_mode`) | 2 | 2 | 4 |
| imu `gyro_z.bias` (0.0087 / 0.0175 / 0.0524 rad/s) | 3 | 2 | 6 |
| imu `gyro_z.drift_rate` (0.001 / 0.005 / 0.02) | 3 | 2 | 6 |
| imu `gyro.noise_sigma` (0.02 / 0.05 / 0.15) | 3 | 2 | 6 |
| imu intermittent (`intermittent_drop_prob` 0.1 / 0.3 / 0.6) | 3 | 2 | 6 |
| imu stuck / dropout (`failure_mode`) | 2 | 2 | 4 |

Plus `matrix_compound_heldout.yaml`: ~10 eval-only runs pairing two simultaneous
faults at magnitudes **absent from the training matrix** (e.g. wheel bias 0.25 +
imu drift 0.01), with staggered onsets so the runs are not degenerate.

Every run: 150 s duration, fault onset at t = 40 s. That leaves ~35 s of clean
post-window-fill data before onset, giving both a false-positive measurement
window and a clean/faulted contrast **within** each run.

**As built** — 54 runs exactly, as targeted, with two corrections to the table
above:

- **`gyro.noise_sigma` does not exist.** `noise_sigma` is declared per *axis*
  (`gyro_x` … `accel_z`); the `gyro`/`accel` scopes carry only the spike and
  saturation knobs (`imu_fault_injector.py:118-130`). Built as
  `gyro_{x,y,z}.noise_sigma` moved together, which is also the more meaningful
  fault — broadband gyro noise is a whole-sensor degradation, not a per-axis
  one.
- **The imu intermittent family needs `failure_mode: intermittent` alongside
  the probability.** `intermittent_drop_prob` is inert unless the mode is set
  (`fault_web._disabled_state`), so as literally specified that family would
  have recorded six clean runs *labeled as faulted* — poison in the training
  set rather than a missing row. The matrix format grew an `extra_params` field
  for this, and a regression test asserts it.

The matrix declares **families, not runs** — one parameter (or a set moved
together) swept over magnitudes and crossed with the motions — and is expanded
by `matrix.py`. Seeds are derived from a CRC of the run identity rather than
from enumeration order, which is what lets the T5 pilot be a *filtered subset*
of this same file instead of a second file to keep in sync: the six pilot runs
get the same `run_id`s here as in the full sweep, so T6 skips their bags as
already recorded. Expansion validates every parameter name and value type
against `fault_web.SCHEMA`, so an invalid magnitude fails `--dry-run` (and the
test suite) rather than the third hour of collection.

### T5 — Pilot — **RUN 2026-09-11; GREEN on `straight`, RED on `figure8`**

`figure8` × {wheel bias, imu `gyro_z` bias} × 3 magnitudes.

Export all 6 twice (Decision 2 — with and without `--include-filter-internals`),
assemble, smoke-train. Gates before spending 3 hours on T6:

1. `fault_<key>_<param>__active` flips within ~1 s of the scheduled onset.
2. `label_R_win_<sensor>_<component>` visibly rises after onset.
3. **Magnitude monotonicity** — median `log_label_R_win_wheel` strictly
   increases across the three bias levels. This is the single most informative
   test that labels, residuals, ground-truth alignment and injection are all
   wired correctly. If it fails, nothing downstream is worth running.
4. `excluded_raw_cov_*` present in the CSV, absent from the manifest's
   `features` list.
5. Assembler produces disjoint train/test `run_id` sets.

Also re-export `run001` here. Its on-disk CSV predates commits `ef9e6fe` /
`5690852`, so it has no `log_label_R_win_*` columns and no `run_config` block in
its manifest.

**As run.** `run_matrix --family wheel_bias --family imu_gyro_bias --motion
figure8` — 6 runs, 22.9 min wall, **6 recorded / 0 failed**, each exported four
ways. Collection itself is sound; the gates are not green. Checked by
`ros2 run aiasf_scenarios check_pilot` (same filters), which automates gates
1–4; gate 5 needs T7 and is deliberately not checked.

| Gate | Result |
|---|---|
| 1 onset | **PASS 6/6** — `__active` flips +0.6 s … +1.3 s after the driver's call, inside the predicted ±1 s `fault_web` quantization |
| 2 label rises | **FAIL 5/6** — only imu L3 rises (×1.06); the wheel label *falls* ~25 % at onset in all three runs |
| 3 monotonicity | **wheel_bias PASS** (log 3.890 → 3.896 → 3.960) but barely; **imu_gyro_bias FAIL** (1.479 → 1.451 → 1.756, non-monotonic L1→L2) |
| 4 excluded cov | **PASS 6/6** — 4 `excluded_raw_cov_*` present, none in `features` |

**The failure is in the labels, not in collection.** The injected fault
demonstrably reaches the data and scales correctly: the wheel-odometry-minus-gyro
cross-check shifts −0.068 / −0.085 / −0.121 rad/s across bias 0.05 / 0.15 / 0.4.
Features respond monotonically; labels do not. Two causes, both already named in
this document:

1. **§5's `R_base` fallback, now measured rather than suspected.** Clean-run
   `label_R_win_wheel` sits at 50–115× nominal, so an 8× change in fault
   magnitude moves it ~7 %. The IMU label is far better behaved (~5× nominal),
   which is consistent with the pose/twist fallbacks being wrong by more than
   the angular-velocity one. This is the *first* direct evidence for §5, and it
   promotes it from "settle before T9" to "settle before the pilot can pass".
2. **The lowest magnitude levels may be under the label's noise floor.**
   `gyro_z.bias` 0.0087 and 0.0175 rad/s (0.5 and 1.0 °/s) are indistinguishable
   from each other; only 0.0524 (3 °/s) separates. Whether to raise L1/L2 is a
   decision to take *after* §5, since a mis-normalized label cannot say where
   the floor actually is.

**Two measurement traps found while building `check_pilot`**, both of which
made the pipeline look broken when it was not — record them, because any
hand-check of these labels will hit them too:

- The label swings ~2× within one `figure8` period (20 s). A pre-onset window
  of a different length to the post-onset window compares phase, not fault.
  The gates now use adjacent, equal-length, whole-period windows.
- Every run opens with a startup transient: the label peaks ~2× in the first
  30 s and then decays for the rest of the run. A "clean baseline" window
  anchored at t=0 measures that transient. This also means the *within-run*
  clean/faulted contrast this plan relies on is weaker than assumed — the
  usable clean segment is roughly t=25 s to onset, not t=0 to onset.

**Not done in this pass:** re-export of `run001`, and gate 5 (needs T7).

**Second pass, after §5.2's motion-conditioned `R_base`.** The pilot's six bags
were re-exported (no re-collection) and three `wheel_bias × straight` runs
added, because §5.3 showed the pilot's `figure8` choice is the worst case for
wheel faults:

| Selection | Gates |
|---|---|
| `wheel_bias × straight` | **ALL PASS** — monotonic, log 6.635 → 8.452 → 10.717 |
| `imu_gyro_bias × straight` | **ALL PASS** — monotonic, log 3.562 → 4.950 → 7.140 |
| `wheel_bias × figure8` | onset + excluded pass; response and monotonicity fail (§5.3) |
| `imu_gyro_bias × figure8` | onset + excluded pass; response and monotonicity fail (§5.3) |

12 runs total (6 original pilot + 3 `wheel_bias × straight` + 3
`imu_gyro_bias × straight`), plus the 4 clean baselines. **The pipeline is
proven end to end:** given a calibrated denominator and a motion in which the
fault is observable at all, every gate passes for both sensors and the
magnitude ordering is clean over three to four orders of magnitude. Onset
latency is +0.49 s to +1.30 s throughout, inside the predicted ±1 s
`fault_web` quantization.

**Gate 5 — PASS (2026-09-11, third pass).** T7 assembles all 16 `ekf_local`/
`int` runs into 9 train / 3 val / 4 test runs with pairwise-disjoint `run_id`
sets, asserted both on the assignment and on the written CSVs, and no held-out
`(family, magnitude)` cell appears in `train.csv`. All five pilot gates are now
green.

**Two measurement traps found while building `check_pilot`**, both of which
made the pipeline look broken when it was not:

- The label swings ~2× within one `figure8` period (20 s), so a pre-onset
  window of a different length to the post-onset window compares phase, not
  fault. The gates now use adjacent, equal-length, whole-period windows.
- Runs open with a startup transient — under the old constant `R_base` the
  label peaked ~2× over the first 30 s then decayed 6× across the run *with no
  fault injected*. Verified against the clean runs: a faulted run's ×0.41–0.45
  "drop" at onset was matched by ×0.47 on a clean run at a synthetic onset.
  Gate 2 was measuring the transient. **The reliable comparison is faulted vs
  a clean baseline run at matched elapsed time, not within-run before/after** —
  a within-run contrast is only trustworthy once §5.2's calibration removes
  the drift.

**Next action before T6:** settle the motion/fault pairing (§5.3). The current
matrix crosses every family with both motions; on the evidence, `figure8` wheel
rows carry no detectable fault signal, so ~24 of the 54 runs would be
collected as unlearnable rows. Options are to pair each family with the motion
that makes its fault observable, to keep both and accept the `figure8` rows as
hard negatives / FPR material, or to widen magnitudes so faults exceed the slip
error. Not a decision to take inside this plan.

**Not done in this pass:** re-export of `run001`, and the `ekf_global`
`R_base` model (only `ekf_local` is fitted, so global exports still use the
constants and say so in the run log).

### T6 — Full matrix *(needs T5 green — **currently blocked**, ~3 h sim + oversight)*

`run_matrix.py matrix_mvp.yaml`, then `matrix_compound_heldout.yaml`.
Unattended, but check the run log for failures partway. Then batch-export every
bag twice.

### T7 — Dataset assembler — **DONE 2026-09-11**

New modules in `aiasf_dataset`: `assemble.py`, `splits.py`, `standardize.py`,
plus an `assemble_dataset` console script in `setup.py`. Uses pandas/numpy only,
so it runs in the existing ROS python with no new dependency.

1. **Discover** runs: glob `<datasets>/*.csv` + sibling `.manifest.json` + the
   originating bag's `scenario.json`.
2. **Pivot to one row per tick (§2.1).** Do *not* use `df.pivot` — feature
   columns are already sensor-prefixed (`wheel_*`, `imu_*`), so pivoting
   double-prefixes them. Instead split the frame by `sensor_id`, drop all-NaN
   columns from each part, and outer-merge the parts on `tick`, de-duplicating
   the columns that are global rather than per-sensor: `stamp`, `xcheck_*`,
   `fault_*`. §2.1 is explicit that `xcheck_*` must be de-duplicated, not
   suffixed per sensor.
3. **Presence bits (§2.4):** `present_<sensor> = 1` where that sensor
   contributed a row at that tick, else `0`; then zero-fill its feature block.
   Never impute a plausible-looking value.
4. **Reconcile schemas across runs.** Feature column sets must be *identical*
   across runs — assert and fail loudly, since a difference there is a bug, not
   data. Only `fault_*` columns may legitimately differ (they depend on which
   injectors `fault_web` saw online); union those and fill missing with NaN.
   Assert every run's `manifest["run_config"]["include_filter_internals"]`
   matches — silently mixing the two Decision-2 variants would corrupt the input
   width.
5. **Run-level split (§4.3).** Group by `run_id`; assign whole runs. Test =
   designated unseen `(fault_family, magnitude_level)` cells + the entire
   compound set. Val = different runs drawn from training families. Persist the
   assignment as JSON so it is auditable and reproducible. Never split rows —
   consecutive ticks share ~95 % of their window.
6. **Standardization (§2.5).** Fit μ/σ over feature columns on **train rows
   only**, excluding `present_*` (already 0/1). Guard `σ == 0 → 1.0`. Write
   `standardization.json` next to the split.
7. **Persist resolved columns:** ordered `feature_columns`, `label_columns`
   (`log_label_R_win_<sensor>`), `mask_columns`. The model derives its input
   width from this file — §2.2 requires the width be derived from config, never
   hard-coded.
8. Output per-split parquet/CSV plus `dataset_manifest.json`.

Reuse `csv_writer.classify_columns` (`csv_writer.py:10-33`) for column grouping
rather than re-deriving the prefix rules.

Tests: pivot round-trip on a synthetic two-sensor frame; presence bit set
correctly for a missing sensor; **leakage test** asserting
`set(train.run_id) & set(test.run_id) == ∅`; standardization fitted on train
only.

**As built.** `assemble.py`, `splits.py`, `standardize.py` and an
`assemble_dataset` console script, exactly as scoped, plus 35 tests
(`test_assemble.py`, `test_splits.py`, `test_standardize.py`; 60 in the package
now). Run against the 16 bags on disk:

    ros2 run aiasf_dataset assemble_dataset --datasets ~/datasets --bags ~/bags \
        --ekf ekf_local --variant int --out ~/datasets/assembled/ekf_local__int
    16 runs -> ... (ekf_local/int, input_dim=64, heads=2)
      train   9 runs     6652 rows
      val     3 runs     2213 rows
      test    4 runs     2951 rows
      held-out cells: [['imu_gyro_bias', 3], ['wheel_bias', 3]]

**Input width lands exactly where `RELIABILITY_MODEL_DESIGN.md` §2.2 predicts**
— 64 for `ekf_local`/`int` and 95 for `ekf_global`/`int` — derived from the
manifests, never counted by hand. The two signal-only variants come out at 56
and 83.

Beyond the plan as written:

- **The split policy needed a default, and the plan only said "designated
  cells".** Default is now: hold out the **highest** magnitude of every swept
  family, plus every compound run. Extrapolating past the largest fault seen
  in training is the harder question and keeps every family in training at its
  lower levels. `--heldout-cell wheel_bias:2` overrides. A family with only one
  observed level is never held out — that would silently convert an
  unseen-magnitude test into an unseen-*type* test.
- **A separate loss mask is emitted**, `label_mask_<sensor>`, distinct from
  §2.4's `present_<sensor>`. T8 already calls for keeping them apart; the
  assembler is where the distinction has to be materialized, because a sensor
  can be present in the features and still have a NaN label.
- **Rows carry their scenario metadata** (`run_id`, `motion_pattern`,
  `fault_family`, `fault_magnitude_level`, `compound`, `seed`, `onset_stamp`,
  `t_rel`). `onset_stamp` comes from `applied_schedule`'s `t_applied_abs`, not
  from the `fault_*__active` columns, per §4.3 — T10 measures latency against
  it and would otherwise inherit `fault_web`'s ±1 s quantization.
- **`diag_*` and `excluded_raw_cov_*` are dropped by default**
  (`--keep-analysis-columns` keeps them). They are never features either way,
  but a file that does not contain the cheat cannot leak it.
- **A missing `run_config["r_base_model"]` is normalized to `"constant"`,
  not rejected.** The key was added to the manifest by the same change that
  introduced the conditioned model, so its absence *means* the constants were
  used. Rejecting would have made the pre-calibration clean baselines
  unusable; a genuine mix of denominators still fails.

**One finding about the data on disk, not about the code.** Only
`ekf_local`/`int` currently assembles across all 16 runs. `ekf_local`/`noint`
is refused because it is a **genuine** mix: the six `straight` runs added in
T5's second pass were exported with the conditioned `R_base`, while the six
`figure8` pilot runs and the four clean baselines still carry their
pre-calibration `noint` export. Both `ekf_global` variants assemble but are
uniformly constant-denominator, which is the §5.2 gap T5 already recorded.
Re-exporting those ten bags in the `noint` variant is cheap (no re-collection)
and is worth folding into T6's unattended time.

**`colcon test` was reporting a green "Ran 0 tests" for both packages.**
Neither `setup.py` declared `tests_require=['pytest']`, so colcon fell back to
`setup.py test` — unittest discovery, which finds nothing in a pytest suite and
exits OK. Every `colcon test` claim in §6 was therefore vacuous, while the same
tests passed under a direct `pytest`. One line in each `setup.py`; `colcon test`
now runs 60 tests in `aiasf_dataset` and 30 in `aiasf_scenarios`.

**One path still unexercised by real data.** Across all 16 runs, wheel and IMU
emit rows at exactly the same ticks — presence rate 1.0 for both sensors, zero
NaN feature cells filled — so §2.1's `run001` observation holds matrix-wide.
The zero-fill/presence-bit path is therefore covered only by tests until the
matrix's dropout families are collected in T6.

### T8 — MLP + trainer — **DONE 2026-09-11**

New **plain-Python** package `aiasf_model/` with `pyproject.toml`, run from its
own venv — deliberately *not* an ament package. `torch` and `sklearn` are not
installed, and system numpy is pinned at 1.21.5; `pip install torch` pulls
`numpy>=1.22` and would upgrade numpy out from under every ROS package in the
workspace — exactly the hazard `aiasf_dataset/README.md` §2 documents for
pandas. The trainer needs no `rclpy`, so isolation costs nothing.

- `model.py` — `ReliabilityMLP(in_dim, hidden=128, depth=2, dropout=0.1, heads=[…])`,
  literally §4: `Linear→LayerNorm→ReLU→Dropout` ×2 shared trunk, then
  `Linear(128→64)→ReLU→Linear(64→1)` per head, **linear output, no clamping**
  (§3.2). `in_dim` and `heads` come from T7's resolved column lists.
  Width/depth/dropout are config values, not constants (§4).
- `loss.py` — `masked_huber(pred, target, mask, delta=1.0)`, i.e.
  `L = Σ mₛ·Huber(ŷₛ−yₛ) / Σ mₛ`, with `mₛ = 0` where the label is NaN. Keep the
  loss mask and the §2.4 presence mask as **separate tensors**: they are related
  but not identical — a sensor can be present in the features and still have an
  unusable label.
- `data.py` — loads T7 output, applies the persisted μ/σ (passing `present_*`
  through untransformed), builds `TensorDataset`s carrying `(x, y, mask)`.
- `train.py` — AdamW lr 1e-3 / wd 1e-4, batch 256, cosine decay with 10 %
  warmup, early stop on val loss patience 20, fixed reported seed. Writes
  `checkpoint.pt`, `train_config.json`, and **copies `standardization.json` and
  the column lists next to the weights** — §2.5 requires an EKF at inference to
  apply the identical transform.
- `inference.py` — §5's `ratio = exp(ŷ)`, `w = clip(1/ratio, 0.05, 1.0)`,
  `R_eff = R_base / w`, kept **outside** the model so §4.3's three candidate
  mappings stay drop-in against the same trained weights.

This is genuinely unblocked: `in_dim` is a length, not data. Develop against a
synthetic fixture (random tensors + a fabricated column list) with three tests —
output shape per head, masked loss ignores a NaN head, overfit-10-batches.

**As built.** `aiasf_model/` exactly as scoped — `config.py`, `model.py`,
`loss.py`, `data.py`, `train.py`, `evaluate.py`, `inference.py` — with 40 tests.
Model comes out at **41,986 parameters** for the 2-head local config, against
§4's predicted ≈42.0 k. Trained on the 16 runs on disk:

    env -u PYTHONPATH .venv/bin/python -m aiasf_model.train \
        --dataset ~/datasets/assembled/ekf_local__int --out ~/models/ekf_local__int__mlp
    41,986 parameters (128x2, dropout 0.1)
    early stop at epoch 57 — best val loss 0.13351 @37 (8.0 s)

Beyond the plan as written:

- **`evaluate.py` was pulled forward from T9.** It shares `data.py` and is
  small, so T9 becomes a matter of running it across the four variants rather
  than writing it first.
- **A `DatasetContract` leakage guard.** §2.3's forbidden columns are not
  merely "not selected" — the contract *asserts* that no `excluded_raw_cov_*`,
  `diag_*`, `fault_*`, `label_*`, `stamp` or `sensor_id` ever appears in
  `feature_columns`, and refuses the dataset if one does. The split CSVs carry
  **287 columns for 64 features**, so the cheat is genuinely present in the
  file and one positional slice away.
- **The NaN-label trap needed handling in two places.** A NaN label paired with
  `mask = 0` still poisons autograd — `0 * NaN` is NaN, not 0 — so masking
  alone does not neutralize it. `data.py` substitutes zeros before the tensor
  exists and `loss.py` re-substitutes defensively; both are pinned by tests.
  `data.py` also *re-derives* the mask from label finiteness rather than
  trusting the assembler's column, so a stale mask cannot train the model on
  garbage.
- **`check_environment()` at every entry point.** Sourcing the ROS workspace
  exports `PYTHONPATH`, which a venv does **not** override: `/opt/ros/humble/...`
  lands *ahead* of the venv's own `site-packages` and shadows the numpy torch
  was built against. This is the exact failure the separate venv exists to
  prevent, and it re-enters through the back door for anyone who sources the
  workspace first. It now fails loudly with the `env -u PYTHONPATH` fix instead
  of dying inside torch.

Two environment findings worth recording:

- **`python3-venv` (ensurepip) is not installed** and installing it needs root.
  Worked around with `python3 -m venv --without-pip` plus `get-pip.py`, so no
  `sudo` was needed.
- **numpy has to be pinned `<2` as well as `>=1.22`.** torch is happy either
  side, but the pandas 1.5 wheels are built against the numpy 1.x C ABI and
  abort with `numpy.dtype size changed ... Expected 96 from C header, got 88`
  as soon as torch's resolver pulls numpy 2.x in. 1.26.4 satisfies both.

**Isolation verified, which was the point of the separate venv:** after the
install the system Python still reports numpy 1.21.5, `import torch` there
still fails, and `colcon test` still runs 90 tests green across `aiasf_dataset`
and `aiasf_scenarios`.

**Smoke metrics — plumbing evidence, not T9's answer.** Against a
predict-the-train-median baseline (MAE, log space):

| Split | wheel | baseline | imu | baseline |
|---|---|---|---|---|
| val | 0.271 | 0.352 | 0.352 | 1.281 |
| test | 0.517 | 2.222 | 0.805 | 1.440 |

It beats the baseline on every split including the held-out L3 magnitudes, and
the inference path yields 19 % of `w` at the floor against §3.2's 77.6 % for
regressing `w` directly — which is the Decision-1/§3.2 argument behaving as
designed. **None of this is a T9 result.** 16 runs is far short of the ~54 the
matrix plans, `R_base` was only just re-calibrated, and only `ekf_local`/`int`
assembles coherently. The label coverage is 1.000 for both sensors across all
three splits, so the masked path and the zero-fill/presence-bit path remain
covered by tests only, exactly as T7 recorded.

### T9 — Train the baseline *(needs T6 + T7 + T8)*

Train four variants: {local, global} × {with, without filter internals}. Report
per-sensor MAE/RMSE in log space against a predict-the-train-median baseline.

Re-check capacity against `RELIABILITY_MODEL_DESIGN.md` §8 — 128×2 was sized for
a training set in the tens of thousands of windows, and ~54 runs × 150 s at a
0.2 s stride is roughly 40 k windows, so the sizing should hold. Confirm rather
than assume.

### T10 — Offline eval *(needs T9)*

Detection latency against `scenario.json`'s `applied_schedule`; FPR on the clean
baseline runs and on the pre-onset segment of every faulted run; weight
calibration; generalization to the held-out compound set
(`PROJECT_PLAN.md` §5 Phase 2, §6).

---

## 5. Open flag — `R_base` is running on fallback values — **now on the critical path**

`ekf_replay.default_covariances` (`ekf_replay.py:38-47`) reads
`default_pose_cov` / `default_twist_cov` / `default_orient_cov` /
`default_avel_cov` / `default_accel_cov` from the EKF YAML — and **neither
`kalmanfilters/config/ekf_local.yaml` nor `ekf_global.yaml` declares any of
them**. So every label normalization currently uses the hardcoded fallbacks
`1e-3` (pose/twist/orient/avel) and `1e-2` (accel) from `ekf_replay.py:23-27`.

This is very likely the source of `RELIABILITY_MODEL_DESIGN.md` §6.1's "median
~156× nominal for wheel" and §3.2's "77.6 % of wheel `w` at the floor" — the
design doc already flags that median as something that "should be re-checked
against a genuinely clean recording before anyone reads it as a fault signal."
Because the training target is a *ratio to `R_base`*, a wrong `R_base` shifts
every label by a constant and drives `w` into saturation at inference.

It does **not** block collection — bags are raw sensor data and re-exporting is
cheap — but it must be settled before T9 reads any label as calibrated.
Cheapest fix: declare the five `default_*_cov` values explicitly in both EKF
YAMLs, matching the nominal sensor specs, then re-export. Worth doing during
T6's unattended sim time.

**Escalated 2026-09-11.** The T5 pilot supplies the direct evidence this
section was missing, and it is worse than "a constant offset". Measured on six
runs with a known, correctly-injected fault schedule:

- clean-run `label_R_win_wheel` sits at **50–115× nominal**, and an 8× change in
  wheel bias (0.05 → 0.4 rad/s) moves the median label by **~7 %** — the fault
  is a small perturbation on a large, wrong baseline;
- the IMU label sits at only **~5× nominal** and does respond at the largest
  magnitude, consistent with the pose/twist fallbacks being wrong by more than
  the angular-velocity one — i.e. the five `default_*_cov` values are wrong by
  *different* factors, so this is not a constant offset that a per-sensor
  intercept could absorb;
- the label also carries a large startup transient (~2× over the first 30 s)
  and a slow decay across the run, which no fault explains.

So this no longer sits behind T9. It blocks **T5**, and therefore T6: collecting
54 more runs is not wrong (the bags are raw), but nothing can be validated until
the normalization is right. Fix §5 first, re-export the six existing pilot bags,
and re-run `check_pilot` before spending three hours of sim.

### 5.1 The proposed fix does not work — `R_base` cannot be a constant

Four clean baseline runs were collected (2 motions × 2 seeds) and calibrated
with `ros2 run aiasf_dataset calibrate_r_base`, which derives each
`default_*_cov` as the value that makes a clean run score exactly 1.0. The
result kills the "declare five constants" fix:

| Category | clean `straight` | clean `figure8` | ratio |
|---|---|---|---|
| `twist` | 4.53e-05 | 5.26e-02 | **1160×** |
| `orient` | 5.38e-12 | 2.99e-04 | ~10¸× |
| `avel` | 1.14e-06 | 8.37e-03 | **7300×** |

**The clean-run residual is governed by how hard the robot is turning, not by
sensor health.** Within the clean `figure8` runs alone, windowed residual MSE
correlates **+0.88 with yaw-rate²**, and its median rises monotonically with
|ω|:

| \|yaw rate\| (rad/s) | 0–0.1 | 0.1–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.9 |
|---|---|---|---|---|---|
| median residual MSE | 0.023 | 0.035 | 0.051 | 0.103 | 0.172 |

That is a **7.4× swing with zero injected fault** — against the ~7 % the label
moves for an 8× change in wheel bias (T5). The motion term dominates the fault
term by two orders of magnitude, which is the actual reason gates 2 and 3 fail.

It also explains both anomalies `RELIABILITY_MODEL_DESIGN.md` already flags
without a cause: §3.2's "77.6 % of wheel `w` at the floor" is the
straight/low-|ω| population, and §6.1's "median ~156× nominal" is the
high-|ω| population. One constant denominator cannot serve both.

A second, independent problem in the same measurement: within `twist`,
`wheel_vx` and `wheel_vyaw` calibrate 19× apart on the pooled clean set (1541×
apart on `straight`), so a single `default_twist_cov` fits neither component
even at one fixed motion.

**Consequence.** `R_base` has to be a *measurement model*, not a scalar — a
function of the motion state, fitted on clean runs, and per component rather
than per category.

### 5.2 Resolved 2026-09-11 — motion-conditioned `R_base`

Implemented as `aiasf_dataset/r_base_model.py` plus a `--model-out` mode on
`calibrate_r_base`, and threaded through `export_bag_to_csv --r-base-model`
(and automatically by `run_scenario`, which picks up
`<datasets>/r_base_model__<ekf>.json` when present):

    R_base_i(w) = a_i + b_i * mean(gt_yawrate^2)      per COMPONENT i

Conditioned on **ground-truth** yaw rate, taken at each residual's own
timestamp. It has to be fault-independent: conditioning on the *measured* rate
would let a yaw-rate fault inflate its own denominator and partly cancel itself
out of the label. Ground truth is available offline, which is where labels are
computed; at inference an EKF substitutes its own fused |ω|, which no single
failing sensor can swing.

**Fitted in log space, and that was the whole difficulty.** Clean `wheel_vyaw`
MSE spans **14 orders of magnitude** (2.2e-15 driving straight to 3.6e-01
mid-turn). Ordinary least squares is dominated entirely by the top of that
range: the first attempt returned an intercept of 2.2e-03 where the true
straight-line floor is ~2e-10, leaving a 21× residual motion gap. The
objective is now `median |log(mse) − log(a + b·ω²)|` — log space gives every
decade equal weight, and the median is robust to the right tail while
centring the log-ratio distribution on zero, which *is* the "clean scores 1.0"
property. Optimized by coarse-to-fine grid search rather than scipy, per
`aiasf_dataset/README.md` §2 on numeric dependencies. A related trap: the
`MIN_INTERCEPT` guard was initially 1e-12, which clamped 500× above the true
2e-15 floor and silently de-calibrated every straight-line window.

**Result — the motion dependence is gone:**

| Clean-run median label | `straight` | `figure8` | motion gap |
|---|---|---|---|
| per-category constant | 0.000045 | 0.0526 | **1160×** |
| affine fit, least squares | 0.151 | 3.122 | 21× |
| affine fit, log space | **0.917** | **0.967** | **1.1×** |

Both motions now sit at ≈1.0, which is what makes the label mean "how degraded
is this sensor" rather than "how hard is it turning". 25 tests in
`aiasf_dataset` pin the properties, including calibration across the full
14-order range.

### 5.3 The remaining blocker is physical, not numerical — turning masks faults

With `R_base` calibrated, **both** fault families separate enormously on
`straight` and **not at all** on `figure8`. Median label vs the clean run of
the same motion:

| Family | motion | L1 | L2 | L3 | monotonic |
|---|---|---|---|---|---|
| `wheel_bias` (0.05/0.15/0.4 rad/s) | `straight` | ×765 | ×4969 | ×41913 | **yes** |
| | `figure8` | ×0.98 | ×0.98 | ×0.96 | no |
| `imu_gyro_bias` (0.0087/0.0175/0.0524) | `straight` | ×57 | ×229 | ×2044 | **yes** |
| | `figure8` | ×1.06 | ×1.00 | ×1.19 | no |

That both sensors behave identically is the point: this is **not** "wheel
faults need straight line, gyro faults need rotation". The clean residual
baseline is near-zero whenever the robot is not turning, so *any* additive
fault stands out against it; once the robot turns, slip and model error swamp
the injected fault for both sensors at once.

The cause is the robot, not the pipeline. **The Husky is skid-steer**: turning
slips all four wheels, so wheel-odometry yaw rate is wrong by design during a
turn. Measured clean wheel `vyaw` residual RMS is **0.0002 rad/s on `straight`
and 0.3193 rad/s on `figure8` — 1600× worse**. An injected bias of ≤0.4 rad/s
on one wheel moves the odometry yaw rate by only ~0.06–0.12 rad/s, i.e. far
*below* the slip error it has to compete with — and, because clean odometry
already carries a systematic +0.089 rad/s yaw-rate error during turns, a
positive `rear_left` bias partly **cancels** it. All three magnitudes reduce
the absolute error, which is why the label falls rather than rises.

**This is a matrix-design finding, not a bug to fix.** §7A.4's blanket
"2 motion patterns × every fault family" assumes both motions are equally
informative. They are not. Since the effect covers both sensors, roughly
**half of the 54-run matrix** — every `figure8` faulted row — would be
collected as rows in which the injected fault is undetectable, and they would
enter training labeled as faulted. That is worse than a wasted run: it is
label noise pointing the model at nothing.

Three defensible responses, and the choice is a design decision:

1. **Pair each family with `straight`** and keep `figure8` only for the clean
   baselines. Cheapest, and every faulted row carries signal — but it drops
   motion diversity, and `PROJECT_PLAN.md` §6 wants generalization across
   motion.
2. **Keep both**, treating `figure8` faulted rows as hard negatives / extra
   FPR material rather than as detection examples. Honest, but needs the
   labels to say so, which the current schema has no field for.
3. **Widen the magnitudes** so a fault exceeds the slip error during turns
   (wheel bias would need to be ≳1 rad/s on the evidence here). Preserves the
   design, but those magnitudes are far outside the "realistic degradation"
   band §7A.4 is aiming at.

Not a decision to take inside this execution plan.

**Not affected:** the recorded bags. Everything above is computed at export
time from raw sensor data, so no re-collection is implied by any choice here.

---

## 6. Verification

| Task | How it is checked |
|---|---|
| T1 | `ros2 param get /noisy_wheel_odom seed`; two runs at the same seed with `noise_sigma > 0` produce byte-identical `/wheel/odom_noisy` sequences. |
| T2/T3 | One `run_scenario` invocation leaves a finalized bag, a `scenario.json`, and no surviving `gzserver`. `ros2 bag info` shows all five topics with non-zero counts, `/fault_state` included. **Verified 2026-09-11:** 6/6 runs, all five topics non-empty (`/fault_state` 760 msgs/run vs `run001`'s zero), no surviving `gzserver`. |
| T4 | `run_matrix --dry-run` expands 54 + 10 runs and validates every parameter name and value type against `fault_web.SCHEMA`. `colcon test` asserts the counts, the held-out flags and seed stability under filtering. |
| T5 | The five pilot gates in §4 — magnitude monotonicity being the decisive one. Automated as `ros2 run aiasf_scenarios check_pilot` (gates 1–4). **2026-09-11: all gates pass on `wheel_bias × straight`; 2 and 3 fail on `figure8` (§5.3).** |
| §5.2 | `calibrate_r_base` reports the clean-run median label per component; 1.0 means calibrated. Cross-check by motion — the `straight`/`figure8` gap is the number that matters (1160× → 1.1×). 25 `aiasf_dataset` tests, including calibration across the full 14-order dynamic range. |
| T7 | `colcon test --packages-select aiasf_dataset` — pivot, presence-bit, leakage and standardization tests, alongside the existing label/`R_base` tests: **60 pass 2026-09-11**. On real data: `assemble_dataset --ekf ekf_local --variant int` over the 16 recorded runs gives `input_dim` 64 (95 for `ekf_global`), disjoint split `run_id`s, and no held-out cell in `train.csv`. |
| T8 | `pytest` in the `aiasf_model` venv — shape, masked loss, overfit-10-batches, plus the §2.3 leakage guard and the PYTHONPATH shadowing guard: **40 pass 2026-09-11**. Isolation re-checked: system numpy still 1.21.5, `colcon test` still 90 green. |
| T9 | Beats a predict-the-train-median baseline on held-out runs; the with/without-filter-internals pair is comparable (`PROJECT_PLAN.md` §7 Q4). |
| End to end | `run_matrix` → `export_bag_to_csv` → `assemble_dataset` → `train.py` with no manual step between them. **All four links verified 2026-09-11** — `train.py` runs against `assemble_dataset`'s output with no manual step, writing a checkpoint that carries its own `standardization.json` and column lists. |

---

## Changelog

- **2026-09-11 (fourth pass)** — T8 built: `aiasf_model/`, a plain-Python
  package in its own venv (torch CPU wheel), with `config/model/loss/data/
  train/evaluate/inference` modules and 40 tests. 41,986 parameters against
  §4's predicted ~42.0 k. The end-to-end chain now runs with no manual step.
  Three things the plan did not anticipate: a NaN label with `mask = 0` still
  poisons autograd (`0 * NaN` is NaN), so zeros are substituted before the
  tensor exists; the split CSVs carry 287 columns for 64 features, so the
  contract now *asserts* that no §2.3-forbidden column is in the feature list
  rather than merely not selecting it; and a sourced ROS workspace exports
  `PYTHONPATH`, which venv does not override, re-introducing the exact numpy
  shadowing the venv exists to prevent — now caught at every entry point.
  Isolation verified: system numpy still 1.21.5, `colcon test` still 90 green.
  Smoke metrics beat the median baseline on all splits but are **not** a T9
  result — 16 runs, one coherent variant, label coverage 1.000 so the masked
  path is still test-only. **T6 is now the critical path.**
- **2026-09-11 (third pass)** — Also fixed a silent verification hole: neither
  package declared `tests_require=['pytest']`, so `colcon test` ran unittest
  discovery, found nothing, and reported OK. Every `colcon test` row in §6 was
  vacuous until now; it runs 60 + 30 tests today. T7 built: `aiasf_dataset/assemble.py`,
  `splits.py`, `standardize.py` and an `assemble_dataset` console script, with
  35 new tests. Pivot to one row per tick, presence bits with zero-fill (labels
  left NaN so the masked loss drops the head), schema reconciliation that
  refuses to mix the two Decision-2 variants or the two `R_base` denominators,
  a run-level split holding out the highest magnitude of every family plus all
  compound runs, and μ/σ fitted on train rows only. Input width comes out at
  §2.2's 64 (`ekf_local`/`int`) and 95 (`ekf_global`/`int`), derived from the
  manifests. **Pilot gate 5 now passes**, so all five T5 gates are green. Two
  things the plan did not anticipate: the split needed a *default* held-out
  policy (and a rule against holding out a family's only level, which would
  quietly turn an unseen-magnitude test into an unseen-type one), and a
  manifest predating `r_base_model` has to be read as `constant` rather than
  refused. Surfaced one data-state problem: `ekf_local`/`noint` on disk is a
  genuine mix of calibrated and pre-calibration exports and is refused until
  those ten bags are re-exported.
- **2026-09-11 (second pass)** — §5 resolved. `R_base` is now a
  motion-conditioned, per-component measurement model
  (`aiasf_dataset/r_base_model.py`, `calibrate_r_base --model-out`,
  `export_bag_to_csv --r-base-model`), fitted in log space over a 14-order
  dynamic range; the clean-run `straight`/`figure8` gap falls from 1160× to
  1.1×. With that in place T5 passes **all** gates on `wheel_bias × straight`
  (×765 / ×4969 / ×41913, strictly monotonic). It still fails on `figure8`, and
  §5.3 records why: the Husky is skid-steer, clean wheel yaw-rate residual is
  1600× worse while turning than driving straight, so the injected bias is
  below the slip error and partly cancels an existing systematic error. That
  makes the blanket "every family × both motions" matrix design (§7A.4) the
  open question ahead of T6 — a decision, not a task. Also corrected two
  measurement traps in `check_pilot` (motion-period phase, startup transient)
  that had made a working pipeline look broken.
- **2026-09-11** — T2, T3 and T4 implemented; T5 run. New `aiasf_scenarios`
  package (`motion`, `spec`, `scenario_driver`, `readiness`, `run_scenario`,
  `run_matrix`, `matrix`, `pilot_gates`), 54-run + 10-run compound matrices,
  30 tests. `sim_custom_ekf.launch.py` now forwards `world_file`/`gui`/`seed`,
  without which T3 step 1 could not run headless at all. Collection is now one
  resumable command through to exported CSVs. The T5 pilot recorded 6/6 runs
  clean but **failed gates 2 and 3**: the fault reaches the features and scales
  correctly, while the labels barely move, which is the first direct evidence
  for §5's `R_base` fallback and puts it on the critical path ahead of T6.
  Four corrections to the plan as written are recorded in T2–T4 (chiefly:
  `gyro.noise_sigma` does not exist, and the imu intermittent family needs
  `failure_mode` set or it silently records clean runs labeled as faulted).
- **2026-09-10** — T1 implemented and marked done. Added
  `husky_sensor_sim/seeding.py`, a `seed` parameter on all three injectors, and
  `seed:=`/`gui:=` launch arguments; documented as `FAULT_INJECTION.md` §9 with
  a table of which faults the seed does and does not cover. Verified against
  running nodes: seeded/unseeded startup paths, int-typed threading through a
  launch file, and rejection of runtime seed changes.
- **2026-09-10** — Initial version. Corrected the assumed dependency
  (collection does *not* depend on the assembler; it depends on the not-yet-built
  scenario runner). Locked the three scope decisions in §3. Recorded three
  findings from the code audit: injectors use unseeded module-global `random`
  (T1), `/fault_state` exists only while `fault_web` runs (T3), and `R_base`
  silently falls back to hardcoded defaults (§5).
