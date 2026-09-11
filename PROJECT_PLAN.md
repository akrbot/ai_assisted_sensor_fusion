# Project Plan — AI-Assisted Adaptive Sensor Fusion for Husky Localization

> **Status:** Living document. This is the single source of truth for project
> direction, architecture, and rationale. Any AI agent or contributor working on
> this repo should read this first to understand *what* we are building and *why*.
> Update this file whenever the plan, methods, or constraints change. Date every
> significant change in the Changelog at the bottom.
>
> **Last updated:** 2026-09-10

---

## 1. Vision & Problem Statement

**Goal:** Build an AI-assisted sensor-fusion system for mobile-robot localization
that is **more robust than a conventionally-tuned EKF** when sensors degrade or
fail.

**Core idea:** Train an AI model that consumes raw/derived sensor data and
predicts a **per-sensor (ideally per-measurement) reliability**. Feed that
reliability into a **custom adaptive EKF** that modulates how much it trusts each
measurement in real time. The hypothesis: learned, signal-level reliability
prediction beats a static, hand-tuned measurement-noise model — especially under
time-varying faults the designer did not anticipate.

**Platform:** Clearpath Husky in Gazebo (this repo). The simulator is the testbed
for *all* algorithm development before any real-hardware consideration.

---

## 2. Honest Research Positioning (READ THIS BEFORE CLAIMING NOVELTY)

This problem lives in a mature field. State the contribution carefully or
reviewers/examiners will (correctly) say "this is just adaptive Kalman filtering."

### 2.1 What the EKF already does
The measurement-noise covariance **R** is *exactly* the reliability mechanism.
Kalman gain `K = P·Hᵀ·(H·P·Hᵀ + R)⁻¹`: large R → small gain → measurement
distrusted. "Predicting reliability and feeding the filter" **is** "populating R
per measurement." We are not inventing a new mechanism — we are inventing a
**better way to populate R**.

### 2.2 The real gap we exploit
In stock `robot_localization`, **R is effectively static** (taken once from the
message covariance fields). Worse, our own sim currently *hand-codes* covariance
inflation when a hard fault triggers (`noisy_wheel_odom.py::_compute_twist_covariance`
and the IMU injector). **That is a cheat** — a real slipping wheel or IMU spike
does not announce itself by inflating its own covariance. A static R cannot track
reliability that changes second-to-second. Our model must infer reliability from
the **signal itself + cross-sensor consistency**, NOT from the injected covariance
field.

### 2.3 The baselines we MUST beat (not strawmen)
- **Static-R EKF** (the current `ekf_noisy`) — weakest baseline, necessary but not sufficient.
- **Innovation-based Adaptive KF (IAE/AKF)** — adapts R online from the innovation sequence (Mehra, 1970s).
- **Variational-Bayes AKF (VB-AKF)** — jointly estimates state and R.
- **Robust KF / outlier rejection** — Huber/M-estimation, chi-square (NIS) gating.
- (Optional, advanced) **KalmanNet** — learned Kalman gain (Revach et al., 2022).

### 2.4 Where defensible novelty actually lives
1. **Anticipatory, signal-level detection.** Innovation-based methods react only
   *after* error appears in the innovation, and **cannot tell a bad measurement
   from a real maneuver / bad prediction** — both produce large innovations. A
   model reading the raw signal + cross-sensor consistency has information the
   innovation sequence does not.
2. **Fault-type-aware weighting.** Bias vs spike vs stuck vs dropout each need
   different handling; a learned classifier can route them.
3. **GPS multipath/NLOS (Phase 4)** is the strongest, most publishable story —
   reliability varies wildly and a learned NLOS detector is genuinely valuable.

**Verdict:** The approach works and is worth doing. Novelty is **incremental, not
foundational** — acceptable for a strong thesis / portfolio project *provided* we
benchmark against the adaptive/robust baselines above, not just static-R.

---

## 3. Current System Inventory (what already exists)

| Component | Topic / Node | Notes |
|---|---|---|
| Ground truth | `/gazebo/model_states` | True pose from Gazebo — **our label source** |
| Clean wheel odom | `/wheel/odom` | Gazebo diff-drive plugin |
| Clean IMU | `/imu/data` | Gazebo IMU plugin, 100 Hz |
| Clean GPS | `/gps/fix` | Gazebo GPS plugin, 10 Hz, RTK-grade (≈0.1 m) |
| Faulted wheel odom | `/wheel/odom_noisy` | `noisy_wheel_odom` node, per-encoder faults |
| Faulted IMU | `/imu/data_noisy` | `imu_fault_injector` node, per-axis/-sensor/global faults |
| Faulted GPS | `/gps/fix_noisy` | `gps_fault_injector` node, noise/bias/drift/multipath/jump |
| GPS → map XY | `gps_odom_{clean,noisy}` → `/odometry/gps_{clean,noisy}` | projects fixes to map frame (ENU→map aligned) |
| RL local EKF | `ekf_clean`/`ekf_noisy` → `/odometry/ekf_{clean,noisy}` | static-R baselines (odom frame); clean owns `odom→base_footprint` |
| RL global EKF | `ekf_global`/`ekf_global_noisy` → `/odometry/ekf_global_{clean,noisy}` | static-R + GPS (map frame); clean owns `map→odom` |
| **Custom EKF** | `kalmanfilters` `ekf_local`/`ekf_global` → `/odometry/ekf_{local,global}` | **hand-rolled 15-state EKF — own-the-filter baseline for adaptive R** |
| Fault web dashboard | `fault_web` → `http://localhost:8080` | browser UI over the three injectors' param services |
| Path plotter | `realtime_path_plotter` | XY vs GT, configurable source set |
| Error plotter | `realtime_error_plotter` | position/heading RMSE vs GT (20 s window), configurable source set |

**Fault injection** is fully runtime-controllable via `ros2 param set` **or the
`fault_web` browser dashboard** (see `husky_sensor_sim/FAULT_INJECTION.md`).
Fault modes available:
- Encoders (×4): `noise_sigma`, `bias`, `scale`, `spike_*`, `failure_mode` (none/dropout/stuck)
- IMU: per-axis (`noise_sigma`/`bias`/`scale`/`drift_rate`/`dead`), per-sensor (`spike_*`/`saturation_*`), global (`dropout`/`stuck`/`intermittent`)
- GPS: per-axis (`noise_sigma`/`bias`/`drift_rate`/`dead`), horizontal (`spike_*` multipath / `jump_*`), global (`dropout`/`stuck`/`intermittent`)

> **Custom EKF status:** the from-scratch 15-state EKF (`kalmanfilters`) is built
> and runs both local and global filters, validated side-by-side against
> robot_localization via `compare_ekf.launch.py`. This means Section 4.2's "full
> custom EKF" already exists — the adaptive-R work can target it directly rather
> than only the covariance-rewriting shim.

**Key physical constants:** wheel_radius=0.1651 m, track=0.555 m, wheelbase=0.512 m.

**This is a strong starting point.** The decisive asset: we control faults AND
have ground truth, so we can **auto-generate a labeled dataset** — the thing that
is normally the hardest part of learned reliability estimation.

---

## 4. Target Architecture

Primary design = **two-stage / decoupled** (interpretable, modular):

```
                 ┌─────────────────────────────────────────┐
 /imu/data_noisy │  Reliability Model (AI)                  │  w_imu, w_odom ∈ (0,1]
 /wheel/odom_noisy ─►  features over sliding window         ├─────────────┐
 (+ cross-checks) │  → per-sensor reliability weight        │             │
                 └─────────────────────────────────────────┘             ▼
                                                          ┌──────────────────────────┐
 /imu/data_noisy ───────────────────────────────────────►│ Adaptive EKF             │─► /odometry/ekf_adaptive
 /wheel/odom_noisy ──────────────────────────────────────►│ R_eff = f(R_base, w)     │
                                                          └──────────────────────────┘
```

### 4.1 MVP shortcut — Covariance-Rewriting Shim (do this FIRST)
Rather than writing a filter from scratch on day one, reuse `robot_localization`:
a shim node subscribes to `/imu/data_noisy` + `/wheel/odom_noisy`, runs the
reliability model, **rewrites the covariance fields** of each message, and
republishes to `/imu/data_adaptive` + `/wheel/odom_adaptive`. A third EKF
(`ekf_adaptive`) consumes those. Zero new filter code; isolates the research
variable (R) cleanly. Mapping: `R_eff = R_base / w` (clamp `w∈[w_min,1]`, keep PSD).

### 4.2 Full custom EKF (later, for total control)
A from-scratch 2D EKF (state `[x, y, θ, v, ω]`) in Python where the reliability
weight modulates R per measurement directly, and supports hard gating
(`w≈0` → reject). Needed if the shim's per-message covariance control proves too
coarse, or for the end-to-end/KalmanNet comparison.

### 4.3 Reliability → R mapping (design choices to test)
- Linear inverse: `R_eff = R_base / w`
- Exponential: `R_eff = R_base · exp(α·(1−w))`
- Gating: `w < τ` → reject measurement entirely
Keep this a tunable, comparable component.

---

## 5. Phased Plan of Action

### Phase 0 — Infrastructure & honest baseline *(mostly done)*
- [x] Sim, dual EKF, fault injection, plotters.
- [ ] **Remove/flag the covariance cheat** for experiments: add a mode where
      faulted sensors report *nominal* covariance (so the filter is NOT told a
      fault occurred — that's the realistic condition the AI must handle).
      **Deferred to stretch** — see §7A.4; documented as a known limitation for
      the 1–3 month MVP result.
- [ ] Scriptable, reproducible scenario runner (drive pattern + timed fault
      schedule + bag record). Deterministic seeds.
- [ ] Offline metrics module: ATE, RPE, position/heading RMSE, drift rate,
      NEES/NIS consistency, per-scenario robustness.

### Phase 1 — Dataset generation *(the linchpin)*
> **Detailed design: see Section 9 (Data Collection Pipeline).** The decisions
> below (I/O contract, ground-truth definition, recording format) are pinned there.
> **Execution plan (task breakdown, dependencies, scope decisions):
> `MVP_EXECUTION_PLAN.md` (2026-09-10)** — the scenario runner, the matrix
> spec, and the pilot-before-full-matrix gate.
- [ ] Define a scenario matrix: motion patterns (straight, turns, figure-8,
      stop-go) × fault types × magnitudes × onset times × single/compound faults.
      **MVP scope (§7A.4):** 2 motion patterns × single-fault-type-at-a-time ×
      3–4 magnitudes (~40–60 runs), plus a small held-out compound-fault set;
      full compound-fault training matrix deferred to stretch.
- [ ] For each run, record synchronized: raw sensors, GT pose, active-fault
      schedule (the injection ground truth).
- [ ] Build a time-aligned `(features, label)` dataset extractor.
- [ ] **Two label families:**
  - *Fault-state* (you know what you injected): type, magnitude, on/off.
  - *Error-derived* (preferred target): reliability ∝ inverse of actual
    measurement error vs GT, or the R that would have minimized estimation error.
- [ ] Hold out whole scenarios for test (no leakage across time windows).

### Phase 2 — Reliability model

> **Design:** `RELIABILITY_MODEL_DESIGN.md` (2026-09-10) — MLP baseline
> architecture, input/output contract, loss, and inference→`R_eff` path.
> All three decisions are now resolved (§7), and the baseline is implemented in
> `aiasf_model/` (see its README). Read the design doc before changing training
> code.

- [ ] **Baseline:** sliding-window features → **small MLP** (resolved
      2026-09-08, §7A.3 — shares the feature pipeline with the temporal model;
      not XGBoost). Must establish this number before anything fancier.
      *Model and trainer built 2026-09-11* (`aiasf_model/`,
      `MVP_EXECUTION_PLAN.md` T8) and the pipeline runs end to end, but **the
      number is not established yet** — that is T9 and needs T6's run matrix.
      Deliberately left unchecked until it is.
- [ ] **Main:** **small 1-layer GRU** over the window (resolved 2026-09-08,
      §7A.3 — committed architecture for the 1–3 month MVP; LSTM/TCN/1D-CNN
      comparison deferred to stretch/future work).
- [ ] Offline eval: detection latency, false-positive rate, weight calibration,
      generalization to unseen fault magnitudes/compounds.
- [ ] **Feature set** (per sensor, per window):
  - Signal stats: mean, var, min/max, range
  - Temporal: 1st/2nd differences (jerk), rate-of-change, zero-variance (stuck),
    saturation detector
  - **Cross-sensor consistency (highest value):** odom-implied yaw rate vs IMU
    gyro_z; accel-implied motion vs odom velocity
  - Message health: arrival rate, gap/dropout detection, time-since-last-msg
  - (optional, if model sees filter internals) NIS
  - **DO NOT** feed the injected covariance field — that is the cheat.

### Phase 3 — Adaptive EKF & evaluation
- [ ] Covariance-rewriting shim + `ekf_adaptive` (Section 4.1).
- [ ] Compare on held-out scenarios: clean EKF (upper bound), static-noisy EKF,
      innovation-adaptive EKF, robust/gated EKF, **adaptive-AI EKF**.
- [ ] Report all metrics from Phase 0. Show *where* the AI wins (which fault
      types, onset latency) and where it doesn't.

### Phase 4 — GPS + global fusion (highest-impact extension)
- [x] Add GPS sensor (clean + noisy) and a **global EKF in the `map` frame**. Done
      via a `gps_odom` projector (`/gps/fix` → map-frame XY odometry, ENU→map
      aligned — see `GPS_ODOM_FRAME.md`) fused as `odom1` in both the RL global
      EKFs and the custom global EKF. (Hand-rolled rather than `navsat_transform`.)
- [x] Add GPS-specific faults: **multipath** spikes, **jumps**, dropouts, drift,
      bias, stuck, intermittent (`gps_fault_injector`).
- [ ] Extend reliability model to GPS (NLOS detection is the headline result).
- [ ] This is the strongest publishable story — prioritize reaching it.

> **Note (2026-06-19):** the GPS *infrastructure* (sensor, faults, global fusion)
> is done across both the RL and custom stacks, ahead of the original ordering.
> The remaining Phase 4 work is the GPS reliability **model** (Phases 1–3 still
> precede it). A `fault_web` browser dashboard now drives all three injectors,
> which accelerates manual scenario exploration.

### Phase 5 — Advanced / optional
- [ ] **End-to-end differentiable filter (KalmanNet-style)** as a comparison to
      the decoupled design.
- [ ] **Indoor:** UWB (range/position) or LiDAR scan-matching/AMCL for absolute
      correction (dead reckoning alone always drifts — needs an absolute ref).

---

## 6. Evaluation Protocol

**Baselines (mandatory):** clean-EKF (oracle upper bound), static-noisy-EKF,
innovation-adaptive EKF, robust/NIS-gated EKF. **Plus** our adaptive-AI EKF.

**Metrics:**
- Trajectory: ATE (absolute), RPE (relative), position RMSE, heading RMSE.
- Drift rate (error growth per metre / per second) during dead reckoning.
- Filter consistency: NEES / NIS within chi-square bounds.
- Robustness: performance distribution across the full scenario matrix.
- Reliability-model quality: detection latency, FPR, weight calibration.
- Compute cost (inference time per cycle) — must be real-time feasible.

**Discipline:** evaluate on **held-out scenarios** (unseen fault types/magnitudes/
compounds), not just unseen time windows. Fixed seeds for reproducibility.

---

## 7. Key Design Decisions & Open Questions

| # | Question | Current stance |
|---|---|---|
| 1 | Reliability target = fault-state or error-derived? | Start with both; lead with **error-derived** (more principled). |
| 2 | Model granularity: per-sensor or per-measurement weight? | Per-sensor first; per-measurement later. |
| 3 | Adaptive filter: shim vs custom EKF? | **Resolved 2026-09-08 — target the custom `kalmanfilters` EKF directly.** It already exists and is validated against `robot_localization`; wire predicted weights into its `R` construction rather than building the covariance-rewriting shim first. See §7A. |
| 4 | Does the model see filter internals (innovation/NIS)? | Optional input; keep a signal-only variant for the clean novelty claim. |
| 5 | Sim-only or real-hardware eventually? | Sim-only for the foreseeable plan. |

*(Append decisions here as they are made.)*

---

## 7A. Timeline-Scoped Study (1–3 month budget)

> **Status:** study completed 2026-09-08, no code changes yet. Answers "what does
> the model need to look like and how much of §5's full plan is achievable" so
> that Phase 1's data-collection design (§9/§10) is sized to a real budget
> instead of the full research programme. First-principles only (no literature
> survey) — grounded in this doc + `R_MATRIX_AND_AI_NOTES.md` + direct
> engineering reasoning about this repo's own fault set and sensor rates.

### 7A.1 Effort reality-check

Rough engineer-day estimates for the full pipeline (EKF-internals exposure →
scenario runner → CSV exporter → model training → EKF integration → baseline
comparison):

| Component | Est. days | Notes |
|---|---|---|
| EKF internals exposure (`ekf_core.py`, `ekf_node_base.py`) | 1–2 | Small, additive, do first whenever coding resumes |
| Scenario runner + fault schedule automation | 3–5 | Parameter-client calls into existing injectors, motion patterns |
| Bag recording + running the scenario matrix | 2–3 | Mostly wall-clock/sim time, low code risk |
| CSV exporter (bag read, truth interpolation, labels, features) | 5–8 | Heaviest new code; needs `rosbag2_py` |
| Dataset assembly + sanity checks | 2–3 | Whole-scenario train/test split, leakage checks |
| Baseline model (MLP, not XGBoost — §7A.3) training + eval | 3–4 | Fast to train; most time is in eval/plots |
| One temporal model training + tuning | 4–6 | See §7A.3 for which one and why only one |
| EKF integration (adaptive-R inference wrapper) | 3–5 | Gated behind a launch flag, no filter-math change |
| Baseline comparisons (static-R + robust/NIS-gated) | 1–2 | Both nearly free — static-R exists, gate is one param |
| Full held-out evaluation + plots | 3–5 | |
| Debugging buffer + thesis writing | 7–10 | Always underestimated — budget it explicitly |
| **Core-path total** | **~34–45 days** | ≈ 7–9 weeks full-time-equivalent |

Fits a 1–3 month window **only if scope stays close to this list** — the full
compound-fault matrix, nominal-covariance dual recording, a genuine IAE/AKF
baseline, GPS-NLOS extension, and an LSTM-vs-GRU-vs-TCN bake-off would each add
real days on top of this. §7A.4/§7A.5 spell out what's MVP vs deferred.

### 7A.2 What's expected of the model (unaffected by timeline)

Unchanged by budget — this is what makes the novelty claim (§2.4) defensible:

- **Task:** one shared model, multi-head, regresses `log(R̂_sensor)` (log
  measurement-noise variance) per sensor — not the weight `w` directly. `w` is
  a downstream, saturating transform of `R` (§4.3); training on `w` compresses
  exactly the large-R region (hard failures) where gradient signal matters
  most. Convert `R̂ → w` only at inference time via whichever `R_eff =
  g(R_base, w)` mapping is chosen — this also decouples the trained model from
  that choice.
- **Input:** per-sensor windowed signal features (raw value, innovation, NIS,
  `S`-diagonal — the innovation/NIS/`S` features require the §10.4 EKF-exposure
  change — windowed mean/var/min/max, 1st/2nd difference, stuck/saturation
  flags, arrival-rate/gap) **plus cross-sensor consistency features** (odom
  yaw-rate vs gyro-z, accel-implied vs odom-implied motion, odom-vs-GPS
  displacement) — the highest-value, hardest-to-fake signal per §2.4; must not
  be dropped under time pressure.
- **Ground truth:** error-derived oracle R (`residual = z − H·x_true`, `x_true`
  linearly interpolated between the two bracketing 30 Hz `/gazebo/model_states`
  samples at each measurement's exact stamp — strictly better than the
  plotters' zero-order-hold, which is fine for a live GUI but not label
  quality). Never the injected fault σ.
- **Window:** 4.0 s at the EKF's 50 Hz tick (200 steps), resampled to one
  common 50 Hz timeline (not three native-rate streams) — justified by IMU
  drift being the slowest fault dynamic in the injector set, and by wanting
  2–3 GPS fixes of before/after context around a spike/jump. Repo-specific,
  first-principles justification, not a swept hyperparameter — a documented
  starting point.

### 7A.3 Architecture decision: small GRU, skip the bake-off

With a 1–3 month budget the realistic training set is tens of thousands of
windows (not millions) from a deliberately-scoped scenario matrix (§7A.4) —
**model capacity is not the bottleneck, feature/label quality is.**

- **Baseline (Phase 2 "Baseline" item): small MLP, not XGBoost.** The input is
  already a fixed-size windowed-feature vector, so an MLP shares almost all
  pre/post-processing with the temporal model (same features, loss, harness) —
  cheaper than also standing up a separate GBDT pipeline for a result whose
  only job is establishing the floor. Fall back to XGBoost only if the MLP
  looks suspiciously weak and an optimization-vs-feature-ceiling question needs
  ruling out.
- **Temporal model (Phase 2 "Main" item): one small 1-layer GRU**, hidden size
  32–64 — not LSTM/TCN/1D-CNN. A GRU has ~25% fewer parameters than an LSTM at
  the same hidden size (2 gates vs 3) — faster to train, a real iteration-speed
  win at this data scale. A causal 1D-CNN/TCN is a legitimate faster
  alternative (fully parallel) worth a "future work" footnote, but a full
  LSTM-vs-GRU-vs-TCN comparison is real separate work (≈4–6 more days) that
  trades against the debugging/writing buffer — deferred, not part of the MVP.
- **Free ablation:** because the MLP baseline and the GRU share the same
  feature pipeline, "does temporal modeling help over an MLP on identical
  features" is a clean, reportable result on its own — report both, don't
  discard the baseline once the GRU is trained.

### 7A.4 Revised MVP data-collection scope

**In scope for the MVP:**
- Scenario matrix: **2 motion patterns** (straight-line, figure-8) ×
  **single-fault-type-at-a-time** per sensor × 3–4 magnitude levels — not
  fully crossed with motion × magnitude × sensor (combinatorial explosion).
  Target **~40–60 short runs** (2–3 min each, ≈2–3 hours of sim time).
- A **small held-out compound-fault set** (~10 runs, 2+ simultaneous faults),
  eval-only — cheap generalization story without a full compound training
  matrix.
- **Cheat-covariance recording only** for now; nominal-covariance
  dual-recording deferred (see below) — document as a known
  threat-to-validity in the writeup.
- Ground-truth interpolation and window/stride: unchanged from §7A.2 — cheap
  to build correctly once, directly gates label quality.

**Deferred to stretch (only if time remains inside the 3-month window):**
- Full compound-fault *training* matrix.
- Nominal-covariance honest-mode dual recording (Phase 0 checklist item).
- LSTM-vs-GRU-vs-TCN architecture comparison.
- GPS NLOS / Phase 4 model extension (the plan's own "most publishable" story).

### 7A.5 Evaluation scope — one real tension flagged

§6 calls the full baseline hierarchy (clean-EKF, static-noisy-EKF,
**innovation-adaptive EKF (IAE/AKF)**, robust/NIS-gated EKF, adaptive-AI EKF)
mandatory. Clean-EKF and static-noisy-EKF already exist. Robust/NIS-gated is
nearly free (`mahalanobis_threshold` is already wired through `EkfCore`/
`EkfNodeBase` — just needs to be set and run across the scenario matrix).
**Innovation-adaptive EKF (IAE/AKF) does not exist anywhere in this repo and is
genuine, separate implementation work**, not covered by the MVP effort table
in §7A.1. This is a real risk to the "mandatory baselines" requirement under a
1–3 month budget — if IAE/AKF turns out to be a hard requirement, something
else in §7A.1/§7A.4 needs to be cut to make room; decide explicitly once the
MVP is underway and pace is clearer, rather than assuming it fits by default.

---

## 8. Glossary
- **R** — measurement noise covariance (the reliability knob).
- **Q** — process noise covariance.
- **Innovation** — measurement minus prediction (`z − H·x̂`).
- **NIS / NEES** — normalized innovation/estimation-error squared (consistency checks).
- **ATE / RPE** — absolute / relative trajectory error.
- **NLOS** — non-line-of-sight (GPS multipath fault mode).
- **AKF / VB-AKF** — adaptive / variational-Bayes adaptive Kalman filter.

---

## 9. Data Collection Pipeline — Detailed Design *(Phase 1 linchpin)*

> **Status:** design agreed 2026-06-22, **not yet implemented**. This section is
> the spec to review before writing any pipeline code. It answers the two gating
> questions: *what is the data* and *what is the ground truth*.

### 10.1 Decision summary (what we settled)
| Decision | Choice | Rationale |
|---|---|---|
| Model task | **Adaptive R** (per-sensor reliability), *not* end-to-end pose | Keeps the trusted EKF as the math core; AI only modulates trust. Matches §2.1, §4. |
| Model topology | **One shared model, per-sensor outputs** (multi-head) | Sees cross-sensor consistency — the real novelty (§2.4, R-notes §4-B). Not N separate models. |
| Ground-truth label | **Error-derived oracle R** from `/gazebo/model_states`, *not* injected σ | Correct for all fault types (bias/drift/spike), unlike σ-based R (R-notes §2). |
| Recording format | **Both** — rosbag (raw fidelity) **+** offline CSV exporter (training rows) | Bag is replayable/lossless; CSV is model-ready. Decouples collection from feature design. |
| Fault flag | Logged for **labels & eval only**, never a model input | Feeding it back is the "cheat" (§2.2). |

### 10.2 The I/O contract (this *is* "what is the data")
The model is the function:

```
f( per-sensor behaviour features over a sliding window )
        → per-sensor reliability  w_wheel, w_imu, w_gps ∈ (0,1]
        → applied to the filter as  R_eff = g(R_base, w)   (§4.3)
```

**INPUTS** (per sensor, per update — all signal-level, no self-reported covariance):

| Feature | Why it matters | Source |
|---|---|---|
| innovation `ν = z − H·x̂` (per component) | primary fault tell | EKF update (must be exposed, §9.4) |
| NIS `νᵀ S⁻¹ ν` | scale-free normalized innovation | EKF update |
| `S = H·P·Hᵀ + R` diagonal | filter's own confidence in this measurement | EKF update |
| windowed mean / var / min-max / range of `ν` | separates noise vs bias vs drift | rolling buffer |
| 1st/2nd differences (jerk), zero-variance (stuck), saturation flag | temporal fault signatures | rolling buffer |
| measurement value `z`, arrival rate, Δt-since-last, gap/dropout | spike & dropout context | message header |
| **cross-sensor consistency** (e.g. odom `vyaw` − IMU `gyro_z`; accel-implied vs odom velocity) | highest-value signal; what innovation-only methods lack | time-aligned streams |

> Explicitly **excluded** from inputs: the message's self-reported covariance / R
> field (the §2.2 cheat). It *may* be logged as a column for analysis but must not
> be a training feature in the signal-only variant.

**OUTPUTS / LABELS** (this *is* "what is the ground truth"):

For each sensor measurement `(z, H)` arriving at time `t`, take the nearest
Gazebo-truth pose `x_true(t)` and compute the **error-derived oracle R**:

```
residual_i   = z_i − (H · x_true)_i          # true measurement error, per component
label_R_i    = residual_i²                    # instantaneous squared error
label_R_i^win = Var over sliding window of residual_i   # the R that best explains this sensor now
```

The reliability label is the monotone inverse mapping of `label_R` back through the
chosen `R_eff = g(R_base, w)` (§4.3) — i.e. the `w` that would have made the EKF
use the oracle R. We store **both** the raw `label_R` and the derived `w` so the
model can be trained to regress either target.

Secondary **fault-state label** (kept for evaluation/stratification, per §9.1):
fault type, magnitude, on/off, per sensor — read from the injector params /
`fault_web` state at each timestep.

### 10.3 Truth & topic sources
| Role | Topic | Notes |
|---|---|---|
| Ground-truth pose | `/gazebo/model_states` | extract the Husky model pose+twist; same source the plotters use |
| Faulted sensors (model sees these) | `/wheel/odom_noisy`, `/imu/data_noisy`, `/odometry/gps_noisy` | the realistic degraded inputs |
| Clean sensors (reference) | `/wheel/odom`, `/imu/data`, `/odometry/gps_clean` | optional, for analysis |
| Filter internals | from the custom EKF (`kalmanfilters`) per-update | `ν`, `S`, `NIS` — requires §9.4 |
| Fault schedule (label source) | injector params / `fault_web` state | what was actually injected |
| EKF output (eval) | `/odometry/ekf_{local,global}` | for downstream metric computation |

### 10.4 Required code change — expose EKF internals (the only core change)
`EkfCore.update()` (`kalmanfilters/kalmanfilters/ekf_core.py`) computes
`innovation`, `S`, and `NIS` internally and then **discards them**. To log
features we must surface them:
- Return a small per-update record `{ν, S, NIS, z, H-id, applied}` from
  `update()` (or stash on `self.last_update`), without changing filter math.
- `ekf_node_base.py` sensor callbacks (`add_odom_source` / `add_imu_source`)
  publish/forward that record tagged with the sensor id and stamp.
- Keep it behind a flag/topic so production runs are unaffected.

### 10.5 Components to build
1. **EKF internals exposure** (§9.4) — plus a unit test asserting `ν`, `S`, `NIS`
   match a hand-computed example. *Smallest, do first.*
2. **Scenario runner** (Phase 0 item): scripted drive pattern + timed fault
   schedule + deterministic seed + `ros2 bag record` of the §9.3 topics.
3. **CSV exporter** (offline): reads a bag, time-aligns each sensor update to the
   nearest Gazebo-truth pose, builds the §9.2 feature row, computes the
   error-derived label + fault-state label, writes one training-ready CSV per run.
4. **Dataset assembler**: concatenates runs, applies **whole-scenario** train/test
   splits (no time-window leakage, §5 Phase 1), records scenario metadata.

### 10.6 Open questions for review
- ~~Sliding-window length & stride~~ **Resolved 2026-09-08** — 4.0 s at the
  EKF's 50 Hz tick (200 steps), offline export stride 10 ticks. See §7A.2.
- ~~Alignment policy~~ **Resolved 2026-09-08** — linear interpolation between
  the two bracketing 30 Hz `/gazebo/model_states` samples at each
  measurement's exact stamp (not nearest/zero-order-hold). See §7A.2.
- Where the exporter lives: new package vs a module under `husky_sensor_sim`.
  (Still open — decide when coding resumes.)
- ~~Whether to also emit a "nominal-covariance" variant now~~ **Resolved
  2026-09-08 — deferred to stretch**, documented as a known limitation for the
  MVP. See §7A.4.

---

## 9. Changelog
- **2026-09-10** — Added `MVP_EXECUTION_PLAN.md`: the sequencing plan for
  Phase 1 + Phase 2 (task breakdown, dependency graph, scope decisions,
  verification). Corrected an assumed dependency — the dataset assembler does
  *not* gate data collection, since the exporter's CSV schema is already
  frozen; what gates collection is the not-yet-built scenario runner (§10.5).
  Locked three scope decisions: record GPS but inject wheel+IMU faults only,
  relaunch the full stack per run (per `FAULT_INJECTION.md` §8, drift bias
  clears only on injector restart), and gate the full matrix behind a 6-run
  pilot. Recorded three findings from the code audit that affect §6's
  "fixed seeds" and "detection latency" requirements: the fault injectors call
  an unseeded module-global `random`; `/fault_state` is published only while
  `fault_web` runs (hence `run001`'s empty fault-state group); and
  `ekf_replay.default_covariances` silently falls back to hardcoded `R_base`
  values because neither EKF YAML declares `default_*_cov`. No source code
  changed — planning only.
- **2026-09-10** — Added `RELIABILITY_MODEL_DESIGN.md`: the Phase 2 MLP
  baseline design (input contract incl. the per-tick pivot, per-sensor
  `log R̂` heads over a shared trunk, masked-Huber loss, inference→`R_eff`
  path). Measured the first real exporter output and confirmed §7A.2's
  train-on-`log R`-not-`w` decision empirically (77.6 % of wheel `w` labels sit
  at the 0.05 floor). Flagged a new open issue: error-derived labels are
  degenerate while the robot is stationary (`corr(|vx|, log R) = 0.77`), which
  makes a stuck-at-zero encoder feature-identical but oppositely-labelled when
  parked vs moving. No source code changed — design only.
- **2026-09-08** — Added §7A "Timeline-Scoped Study (1–3 month budget)":
  effort estimate for the full pipeline, resolved the baseline/main model
  choice (small MLP, then small GRU — not XGBoost, not an LSTM/TCN bake-off),
  resolved the window/stride and truth-alignment open questions from §10.6,
  resolved the shim-vs-custom-EKF question (§7 row 3) in favor of targeting
  the custom `kalmanfilters` EKF directly, and scoped Phase 0/1 down to an MVP
  (2 motion patterns, single-fault-at-a-time matrix, cheat-covariance only,
  small held-out compound-fault eval set) with compound-fault training data,
  nominal-covariance dual recording, the architecture bake-off, and GPS-NLOS
  extension deferred to stretch. Flagged the IAE/AKF mandatory-baseline
  requirement as a real schedule risk not yet covered by the MVP estimate. No
  source code changed — study only, ahead of resuming EKF-internals-exposure
  work.
- **2026-06-19** — Synced inventory with the implemented system: added clean/noisy
  **GPS** (sensor, `gps_fault_injector`, `gps_odom` map-frame projection),
  **global EKFs** (RL clean+noisy in the map frame with GPS), the hand-rolled
  **`kalmanfilters`** custom EKF (local+global, validated vs robot_localization
  via `compare_ekf.launch.py`), and the **`fault_web`** browser dashboard. Marked
  Phase 4's GPS sensor + fault items done (model still pending); noted the full
  custom EKF (Section 4.2) now exists.
- **2026-06-12** — Initial plan created. Defined vision, honest novelty
  positioning vs adaptive/robust KF, two-stage architecture with covariance-
  rewriting shim MVP, 6-phase roadmap, evaluation protocol with mandatory
  baselines. Phases 0–2 of the *sim* (fault injection) already complete; AI work
  starts at dataset generation.
