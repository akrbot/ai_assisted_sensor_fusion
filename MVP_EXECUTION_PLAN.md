# MVP Execution Plan — Collection → Assembler → MLP Baseline

> **Status:** Sequencing plan for `PROJECT_PLAN.md` Phase 1 (dataset generation)
> and Phase 2 (reliability model). The architecture is already frozen in
> `RELIABILITY_MODEL_DESIGN.md`; this document answers the *other* question —
> what order to build it in, what is genuinely parallel, and what is blocked on
> what. Every dependency claim below was checked against the tree, not assumed.
>
> **Last updated:** 2026-09-10

Related: `PROJECT_PLAN.md` §7A.4 (MVP data-collection scope), §6 (evaluation
protocol), Phase 1/Phase 2 checklists; `RELIABILITY_MODEL_DESIGN.md` §9 (build
order), §2.1 (the pivot), §4.3 (split discipline); `aiasf_dataset/README.md` §7
(known limitations); `husky_sensor_sim/FAULT_INJECTION.md` §8.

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

Nothing in this repo can produce those runs today. There is no nav2, no
waypoint follower, no drive-pattern script, and no bag-recording automation
anywhere in the tree; `PROJECT_PLAN.md` §10.5 and `aiasf_dataset/README.md` §7
both list the scenario runner as not built.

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
 T7 assembler ────────────────────────────────────────────►┤                        ├─► T9 TRAIN
      (needs only the frozen CSV schema)                   │                        │
                                                           │                        │
 T8 MLP + trainer ─────────────────────────────────────────┘────────────────────────┘
      (needs only the resolved column list — a length, not data)
```

T5 is the convergence checkpoint: the first point where runner, exporter,
assembler and model code all touch the same bytes.

### 2.1 Board

| Ready now (no blockers) | Blocked on the lane above | Blocked on data |
|---|---|---|
| **T1** injector seeding | T3 runner *(needs T2)* | **T9** train MLP *(needs T6+T7+T8)* |
| **T2** scenario driver node | T4 matrix spec *(needs T3)* | T10 offline eval *(needs T9)* |
| **T7** dataset assembler | **T5 pilot — 6 runs** *(needs T4, T7)* | |
| **T8** MLP + trainer | **T6 full matrix** *(needs T5 green)* | |

Three lanes run concurrently. One person can interleave them because T6 is
mostly unattended sim time.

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

### T1 — Deterministic seeding *(ready now, ~1 h)*

`husky_sensor_sim/husky_sensor_sim/{encoder,imu_fault,gps_fault}_model.py` all
call the **module-global, unseeded** `random` (`encoder_model.py:61,63-64`;
`imu_fault_model.py:38,73-74,131`; `gps_fault_model.py:47,83-84,94-95,139`).
§4.3's "fixed seeds, reported" is not achievable as the code stands.

- Declare a `seed` int param (default `-1` = unseeded) in each of the three
  injector nodes, next to the existing `_declare_params` /
  `_declare_encoder_params` blocks, and call `random.seed(seed)` once at node
  init when `seed >= 0`. Each injector is its own process, so module-global
  seeding is per-process and deterministic — no refactor of the model classes.
- Thread `seed` through `sim.launch.py`'s three injector `Node(...)` blocks
  (`sim.launch.py:103-131`) as a new `DeclareLaunchArgument`.
- Add a `gui` launch arg to `sim.launch.py`, forwarded to `gazebo.launch.py`
  (`sim.launch.py:61-67`), default `'true'`. The matrix runs headless; across
  60 runs this is the difference between usable and painful.

**Honest limit — document, do not fix.** The Gazebo IMU and GPS sensor plugins
add their *own* Gaussian noise (`husky_description/urdf/imu.xacro:44-93`),
seeded by Gazebo's internal RNG, reachable only via `gzserver --seed`. Record
the seed in `scenario.json` and state in the writeup that Gazebo-side sensor
noise is reproducible only if `gzserver --seed` is also threaded through. Treat
it as an uncontrolled variable otherwise, rather than claiming bit-exact
reproducibility we do not have.

### T2 — Scenario driver node *(ready now, ~1 day)*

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

### T3 — Run orchestrator *(needs T2, ~1 day)*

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

### T4 — Matrix specification *(needs T3, ~2 h)*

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

### T5 — Pilot: 6 runs end to end *(needs T4 + T7, ~½ day)*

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

### T6 — Full matrix *(needs T5 green, ~3 h sim + oversight)*

`run_matrix.py matrix_mvp.yaml`, then `matrix_compound_heldout.yaml`.
Unattended, but check the run log for failures partway. Then batch-export every
bag twice.

### T7 — Dataset assembler *(ready now, ~2 days)*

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

### T8 — MLP + trainer *(ready now, ~2 days)*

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

## 5. Open flag — `R_base` is running on fallback values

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

---

## 6. Verification

| Task | How it is checked |
|---|---|
| T1 | `ros2 param get /noisy_wheel_odom seed`; two runs at the same seed with `noise_sigma > 0` produce byte-identical `/wheel/odom_noisy` sequences. |
| T2/T3 | One `run_scenario` invocation leaves a finalized bag, a `scenario.json`, and no surviving `gzserver`. `ros2 bag info` shows all five topics with non-zero counts, `/fault_state` included. |
| T5 | The five pilot gates in §4 — magnitude monotonicity being the decisive one. |
| T7 | `colcon test --packages-select aiasf_dataset` — pivot, presence-bit, leakage and standardization tests, alongside the 6 existing `test_label_computation` tests. |
| T8 | `pytest` in the `aiasf_model` venv — shape, masked loss, overfit-10-batches. |
| T9 | Beats a predict-the-train-median baseline on held-out runs; the with/without-filter-internals pair is comparable (`PROJECT_PLAN.md` §7 Q4). |
| End to end | `run_matrix` → `export_bag_to_csv` → `assemble_dataset` → `train.py` with no manual step between them. |

---

## Changelog

- **2026-09-10** — Initial version. Corrected the assumed dependency
  (collection does *not* depend on the assembler; it depends on the not-yet-built
  scenario runner). Locked the three scope decisions in §3. Recorded three
  findings from the code audit: injectors use unseeded module-global `random`
  (T1), `/fault_state` exists only while `fault_web` runs (T3), and `R_base`
  silently falls back to hardcoded defaults (§5).
