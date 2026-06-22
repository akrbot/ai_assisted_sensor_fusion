# Notes — R Matrix, the EKF, and the AI Reliability Model

Personal study notes from working through how measurement noise (**R**) flows
through the Kalman filter in this repo, and how that ties into the AI adaptive-
fusion plan (`PROJECT_PLAN.md`). Written as a revisitable reference, in Q&A form.

Related code: `kalmanfilters/kalmanfilters/ekf_core.py`,
`husky_sensor_sim/husky_sensor_sim/{noisy_wheel_odom,imu_fault_injector,gps_fault_injector,gps_odom}.py`.

---

## 1. Is the covariance (R) updated in the noisy sensor messages?

**Yes — all three injectors recompute the covariance fields on every published
message**, derived from the currently-active fault settings. That covariance is
exactly what a downstream EKF reads in as **R** for that measurement.

| Topic | Where R is set | Source of the numbers |
|---|---|---|
| `/wheel/odom_noisy` | `twist.covariance[0]`, `[35]` | per-encoder `effective_noise_sigma()` propagated through kinematics |
| `/imu/data_noisy` | `angular_velocity_covariance`, `linear_acceleration_covariance` (+ orientation flagged) | per-axis `effective_*_sigma()` |
| `/gps/fix_noisy` → `/odometry/gps_noisy` | `position_covariance` → odom `pose.covariance[0]`,`[7]` | per-axis `effective_sigma()` (×`xy_cov_scale`) |

On hard failures (`dropout`/`stuck`/`dead`/`intermittent`) `effective_*_sigma()`
returns a huge value (≈20 for encoders, ≈100 for IMU/GPS) so R balloons and the
EKF down-weights/ignores the measurement. The IMU also sets
`orientation_covariance[0] = -1` ("orientation invalid") on failure.

### ⚠️ The "covariance cheat" (important caveat)
R is built from the **σ you injected**, not measured from the signal:
- **noise σ** → honest: R = σ² is the true noise variance.
- **bias / scale / drift / spike** → R barely moves; only a small fraction of
  bias/drift folds into `effective_*_sigma`. A biased sensor lies *confidently*.
- **hard failures** → R is artificially inflated, i.e. the filter is *told* a
  fault happened.

This is flagged in `PROJECT_PLAN.md` §2.2 as the cheat. Real sensors don't
announce their own unreliability. The AI's job is to **infer reliability from the
signal + cross-sensor consistency** and rewrite R — not trust the self-reported R.
Phase 0 plans a mode where faulted sensors report *nominal* covariance.

---

## 2. Is the current "R from known faults" an oracle / upper bound for the AI?

Partly. Useful framing, but with corrections.

**Where it holds:** for pure Gaussian-noise faults, the injector sets `R = σ²` =
the *true* noise covariance. With true R and zero-mean white noise, the Kalman
filter is provably optimal. So for noise faults this EKF ≈ the best achievable =
a genuine oracle the signal-only AI is trying to match.

**Where it breaks:**
1. **bias / scale / drift / spike have no "correct R" at all.** R only models
   zero-mean random noise. The optimal response to a bias is to *estimate and
   subtract* it, not inflate R. So here the current covariance is the wrong tool —
   a smarter scheme could **beat** it; "perfect R" is not the true ceiling.
2. **The failure-mode inflation values (20, 100) are hand-picked**, not provably
   optimal — a good-faith oracle, not a tight one.
3. **There's still a higher ceiling:** the clean EKF (no faults).

**To make a legitimate "perfect AI" baseline:** derive the oracle R from
**ground-truth error** (the R that best explains the actual measurement−truth
residual), *not* from the injected σ. This is the "error-derived label" in
`PROJECT_PLAN.md` Phase 1 — correct for all fault types.

### Baseline hierarchy to report
| Filter | Role |
|---|---|
| `ekf_clean` (no faults) | absolute ceiling |
| noisy EKF + **error-derived oracle R** | what perfect AI buys you (target) |
| noisy EKF + **AI-estimated R** | your method |
| noisy EKF + innovation-adaptive / robust R | baselines to beat |
| noisy EKF + **static R** | floor |

---

## 3. How does R work in the filter, and is fusion per-sensor or combined?

Two headline facts:
1. **R is per-sensor, never combined.** Each message has its own small R; they
   are *not* stacked into one big matrix.
2. **Predict and update are separate steps at different times.** Predict runs on
   a fixed timer; update runs *once per sensor message, independently*. Sensors
   are fused **sequentially**, not in one combined shot.

### Each message → a `(z, H, R)` triple
- `z` — what the sensor measured
- `H` — (m×15) selects *which states* this sensor observes
- `R` — (m×m) noise of *those* numbers

| Sensor | `z` | states (H) | R size |
|---|---|---|---|
| Wheel odom | vx, vyaw | 6, 11 | 2×2 |
| IMU | yaw, vyaw | 5, 11 | 2×2 |
| GPS | x, y | 0, 1 | 2×2 |

Different spaces, never merged. There is no global 15×15 "R for all sensors."

### The one line R appears in (`ekf_core.py` `update()`)
```python
S = H @ P @ H.T + R          # innovation covariance
K = P @ H.T @ inv(S)         # Kalman gain
x = x + K @ (z - H @ x)      # state correction
```
- `H·P·Hᵀ` = filter's own predicted uncertainty about this measurement
- `R` = sensor's claimed uncertainty
- **Big R → small K → measurement trusted less.** That's the whole mechanism.

### The actual run loop (interleaved by time)
```
[timer 50 Hz]  predict(dt)              advance state, P grows by Q·dt
[wheel msg]    update(z,H,R_wheel)       correct using ONLY wheel
[imu msg]      update(z,H,R_imu)         correct using ONLY imu
[gps msg]      update(z,H,R_gps)         correct using ONLY gps
[timer 50 Hz]  predict(dt)
...
```
Predict is periodic; updates fire per message (wheel ~500 Hz, IMU 100, GPS 10),
in whatever order they arrive. Many updates can happen between two predicts.

### So how are sensors fused if updates are separate?
**Through the shared state `x` and covariance `P`, over time.** Each update
modifies `x` and `P` (Joseph form: `P = (I−KH)P(I−KH)ᵀ + K R Kᵀ`). The next
sensor's update sees the already-improved `P`, including off-diagonal cross-
correlations between states. Sequential updates with a shared `P` are
**mathematically equivalent** to one big stacked update *when measurements are
independent* (they are) — and handle different rates naturally.

**Mental model:** R is local (per measurement). Predict = "time passed, less
sure." Update = "a sensor spoke, more sure about what it observes." Fusion = the
accumulation of many separate updates into one shared `x`/`P`.

---

## 4. Do I need a separate model to estimate R for each sensor?

**No.** R is fed into the filter per-sensor, but the *model* doesn't have to be.
Three options:

- **A — One model per sensor.** Simple, modular, but **blind to cross-sensor
  consistency** (the most valuable signal).
- **B — One shared model, per-sensor outputs (recommended).** Takes features from
  all sensors, emits `w_wheel, w_imu, w_gps` (multi-head). Sees cross-sensor
  consistency (e.g. odom yaw-rate vs gyro_z), still produces a separate R per
  sensor for each update. This is where the defensible novelty lives.
- **C — Per-measurement weights.** Finer; `PROJECT_PLAN.md` §7 says per-sensor
  first, per-measurement later.

Key distinction: *"R is per-sensor in the filter" ≠ "I need a model per sensor."*
One model can reason across all sensors and emit a reliability per sensor.

Plan: start with A as a baseline number, then move to B for the main result.

---

## 5. Units of R, and what each element of a 2×2 means

R holds **variances and covariances**, so each entry's unit is **the square of the
measurement's unit**.

```
        a            b
 a │  var(a)     cov(a,b) │     diagonal R[i,i] = var = σ²  (this is the σ you set, squared)
 b │  cov(a,b)   var(b)   │     off-diag R[i,j] = cov       (correlated errors? — 0 in this sim)
```
Model: `z = z_true + noise`, `noise ~ N(0, R)`.

| Sensor | `z` | R[0,0] | R[1,1] | off-diag |
|---|---|---|---|---|
| Wheel odom | [vx, vyaw] | var(vx) m²/s² | var(vyaw) rad²/s² | 0 |
| IMU | [yaw, vyaw] | var(yaw) rad² | var(vyaw) rad²/s² | 0 |
| GPS | [x, y] | var(x) m² | var(y) m² | 0 |

Example: GPS `longitude.noise_sigma = 3.0 m` → `R[0,0] = 9.0 m²` (1-σ error 3 m).
Bigger R in `S = HPHᵀ + R` → filter leans on prediction, less on GPS.

Off-diagonal = "do the two errors move together?" Real GPS error ellipses tilt
with satellite geometry (nonzero), but this sim treats axes as independent (0).

---

## 6. Message covariance layouts (how to read `ros2 topic echo`)

### `nav_msgs/Odometry` (e.g. `/wheel/odom`) — two 6×6 matrices, 36 elements each
Order is **[x, y, z, roll, pitch, yaw]**, row-major; diagonal at indices
**0, 7, 14, 21, 28, 35**. Two matrices: `pose.covariance` and `twist.covariance`.

Example `/wheel/odom` pose diagonal:
| idx | DOF | value | meaning |
|---|---|---|---|
| 0 | x | 1e-5 | known |
| 7 | y | 1e-5 | known |
| 14 | z | **1e12** | unobservable — "don't trust" |
| 21 | roll | **1e12** | unobservable |
| 28 | pitch | **1e12** | unobservable |
| 35 | yaw | 1e-3 | known |

**`1e12` = the plugin saying "this DOF is unmeasured."** A diff-drive on flat
ground gets no z/roll/pitch info from wheels, so it reports near-infinite
variance → Kalman gain ≈ 0 → consumers ignore it. Not an error; healthy data.
The 2×2 wheel R comes from `twist.covariance` indices 0 (vx) and 35 (vyaw).

### `sensor_msgs/NavSatFix` (`/gps/fix`) — one 3×3, 9 elements
Axes **[East, North, Up]**, m², diagonal at 0, 4, 8.
| idx | axis | example | σ |
|---|---|---|---|
| 0 | East | 0.01 m² | 0.1 m |
| 4 | North | 0.01 m² | 0.1 m |
| 8 | Up | 0.04 m² | 0.2 m |

`gps_odom` takes index 0 (east→x) and 4 (north→y) → the 2×2 GPS R.
`position_covariance_type` says whether the matrix is valid.

### `sensor_msgs/Imu` (`/imu/data`) — **three** 3×3 matrices, 9 elements each
Diagonal at 0, 4, 8 in all three.
1. `orientation_covariance` — [roll, pitch, yaw], rad². **`[0] = -1` means
   "orientation not available"** (injector sets this on failure). idx 8 = var(yaw).
2. `angular_velocity_covariance` — [ωx, ωy, ωz], (rad/s)². idx 8 = var(gyro_z).
3. `linear_acceleration_covariance` — [ax, ay, az], (m/s²)².

The EKF's 2×2 IMU R = `orientation_covariance[8]` (yaw) +
`angular_velocity_covariance[8]` (gyro_z). Accel covariance is published but the
EKF config ignores accel (kept for completeness / future AI features).

---

## Quick recap
- R is **per-sensor, per-measurement**, sized to that measurement; units = (measurement unit)².
- Diagonal = variance (σ²) of each measured quantity; off-diagonal = correlation (0 here).
- Filter loop: **predict on a timer**, **update once per message**, fused via shared `x`/`P`.
- Injectors **do** update R from the injected σ — but that's the "cheat"; the AI must infer R from the signal.
- Current "R from faults" ≈ oracle **only for noise faults**; use **error-derived R** for a true upper bound.
- AI: prefer **one shared model with per-sensor outputs** (cross-sensor consistency), not N separate models.
</content>
