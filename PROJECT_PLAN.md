# Project Plan — AI-Assisted Adaptive Sensor Fusion for Husky Localization

> **Status:** Living document. This is the single source of truth for project
> direction, architecture, and rationale. Any AI agent or contributor working on
> this repo should read this first to understand *what* we are building and *why*.
> Update this file whenever the plan, methods, or constraints change. Date every
> significant change in the Changelog at the bottom.
>
> **Last updated:** 2026-06-12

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
| Faulted wheel odom | `/wheel/odom_noisy` | `noisy_wheel_odom` node, per-encoder faults |
| Faulted IMU | `/imu/data_noisy` | `imu_fault_injector` node, per-axis/-sensor/global faults |
| Clean EKF | `ekf_clean` → `/odometry/ekf_clean` | owns `odom→base_footprint` TF |
| Noisy EKF | `ekf_noisy` → `/odometry/ekf_noisy` | static-R baseline |
| Path plotter | `realtime_path_plotter` | XY vs GT |
| Error plotter | `realtime_error_plotter` | position/heading RMSE vs GT (20 s window) |

**Fault injection** is fully runtime-controllable via `ros2 param set` (see
`husky_sensor_sim/FAULT_INJECTION.md`). Fault modes available:
- Encoders (×4): `noise_sigma`, `bias`, `scale`, `spike_*`, `failure_mode` (none/dropout/stuck)
- IMU: per-axis (`noise_sigma`/`bias`/`scale`/`drift_rate`/`dead`), per-sensor (`spike_*`/`saturation_*`), global (`dropout`/`stuck`/`intermittent`)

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
- [ ] Scriptable, reproducible scenario runner (drive pattern + timed fault
      schedule + bag record). Deterministic seeds.
- [ ] Offline metrics module: ATE, RPE, position/heading RMSE, drift rate,
      NEES/NIS consistency, per-scenario robustness.

### Phase 1 — Dataset generation *(the linchpin)*
- [ ] Define a scenario matrix: motion patterns (straight, turns, figure-8,
      stop-go) × fault types × magnitudes × onset times × single/compound faults.
- [ ] For each run, record synchronized: raw sensors, GT pose, active-fault
      schedule (the injection ground truth).
- [ ] Build a time-aligned `(features, label)` dataset extractor.
- [ ] **Two label families:**
  - *Fault-state* (you know what you injected): type, magnitude, on/off.
  - *Error-derived* (preferred target): reliability ∝ inverse of actual
    measurement error vs GT, or the R that would have minimized estimation error.
- [ ] Hold out whole scenarios for test (no leakage across time windows).

### Phase 2 — Reliability model
- [ ] **Baseline:** sliding-window features → XGBoost / small MLP. Must establish
      this number before anything fancier.
- [ ] **Main:** 1D-CNN or small GRU/TCN over the window (raw + derived signals).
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
- [ ] Add GPS sensor (clean + noisy) and a **global EKF in the `map` frame** via
      `navsat_transform` (standard two-EKF `robot_localization` pattern).
- [ ] Add GPS-specific faults: **multipath/NLOS**, jumps, dropouts, degraded HDOP.
- [ ] Extend reliability model to GPS (NLOS detection is the headline result).
- [ ] This is the strongest publishable story — prioritize reaching it.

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
| 3 | Adaptive filter: shim vs custom EKF? | **Shim first** (reuse `robot_localization`), custom EKF if needed. |
| 4 | Does the model see filter internals (innovation/NIS)? | Optional input; keep a signal-only variant for the clean novelty claim. |
| 5 | Sim-only or real-hardware eventually? | Sim-only for the foreseeable plan. |

*(Append decisions here as they are made.)*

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

## 9. Changelog
- **2026-06-12** — Initial plan created. Defined vision, honest novelty
  positioning vs adaptive/robust KF, two-stage architecture with covariance-
  rewriting shim MVP, 6-phase roadmap, evaluation protocol with mandatory
  baselines. Phases 0–2 of the *sim* (fault injection) already complete; AI work
  starts at dataset generation.
