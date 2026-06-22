# EKF Q&A Log

> Working log of questions about the `kalmanfilters` package and the answers.
> This is a **scratch/running record** — once the conversation is done we'll
> refactor it into a clean reference document. Keep it raw and chronological
> for now.

---

## Format

Each entry:

### Q<n>: <question>
**A:** <answer>

---

<!-- New Q&A entries get appended below this line. -->

### Q1: Explain `STATE_DIM = 15` in `ekf_core.py` — why 15 elements, and for our 2D diff/skid-drive robot how much of that state can be removed and how would the reduced state matrix look?

**A:**

**Why 15.** The filter copies `robot_localization`'s full 3D rigid-body state under a
constant-acceleration motion model:

```
index:  0  1  2   3     4      5     6   7   8    9      10      11      12  13  14
state: [x, y, z, roll, pitch, yaw,  vx, vy, vz, vroll, vpitch, vyaw,   ax, ay, az]
```

= 6 pose + 6 velocity + 3 linear accel = 15. It's the minimum that lets the
constant-acceleration model close on itself (accel→velocity→pose) while allowing
direct fusion of IMU accelerometers. We keep this exact layout so outputs are
directly comparable to the stock R-L filter (the package's stated purpose).

**What 2D mode already does.** `two_d_mode` doesn't delete states — it pins 7 of
them to ~0 each cycle via `_apply_2d_constraint()` (`ekf_core.py:199`), using
`_planar_zero = [Z, ROLL, PITCH, VZ, VROLL, VPITCH, AZ]` (`ekf_core.py:66`). That
leaves 8 live states: `x, y, yaw, vx, vy, vyaw, ax, ay`. Note `az` is zeroed but
`ax, ay` are kept (deliberate asymmetry — in-plane accel allowed).

**What could be removed for diff/skid-drive.** A diff-drive robot is
non-holonomic (forward + rotate, no sideways translation):

- Keep: `x, y, yaw, vx, vyaw`
- Marginal: `vy` (≈0 for ideal diff-drive; skid-steer slips so some keep it)
- Optional: `ax, ay` (only if fusing an accelerometer)

Minimal diff-drive state = **5**: `[x, y, yaw, vx, vyaw]` (unicycle model).
Skid-steer-with-accel compromise = **7**: `[x, y, yaw, vx, vy, vyaw, ax]`.

**Reduced 5-state model:**
```
state: [x, y, yaw, vx, vyaw]
  x'    = x   + vx*cos(yaw)*dt
  y'    = y   + vx*sin(yaw)*dt
  yaw'  = yaw + vyaw*dt
  vx'   = vx ;  vyaw' = vyaw
P, Q shrink 15x15 -> 5x5. H rows, e.g.:
  wheel odom (vx,vyaw): [[0,0,0,1,0],[0,0,0,0,1]]
  IMU (yaw,vyaw):       [[0,0,1,0,0],[0,0,0,0,1]]
  GPS (x,y):            [[1,0,0,0,0],[0,1,0,0,0]]
```

**Recommendation:** for this project, keep all 15 with `two_d_mode: true`. The
2D constraint already neutralizes unused states cheaply; keeping the R-L layout
preserves the drop-in baseline comparison; and the project goal is adaptive R,
not state minimization. Reducing the state is a good learning exercise but not
the right move here.

---

### Q2: Textbook KFs define the state from exactly what you want to estimate (e.g. `[x]` or `[x, vx]`) and derive the matrices from that. Only ~8 states are useful here — why not just use an 8-state filter? Why 15?

**A:** The principle is correct — minimal state is the textbook-clean design, and
an 8- (or 5-) state filter is the "right" minimal design here. The 15 is an
engineering trade-off, not a math requirement.

**State != measurements.** The state (15) is what the filter tracks internally;
the measurement matrix `H` is what each sensor observes. This code only ever
*observes* ~6 components: wheel odom -> `vx,vyaw`; IMU -> `yaw,vyaw`; GPS ->
`x,y` (see `ros_helpers.py`). Unmeasured states like `x,y` are still *estimated*
by propagating the motion model + covariance cross-correlations in `P` (odom
measures `vx`, the model couples `vx -> x`). So 15 means "track 15, observe 6,"
not "measure 15."

**Why carry 15 anyway:**
1. **Drop-in equivalence with `robot_localization`** (dominant reason). The
   package exists to be validated side-by-side against stock R-L, which uses this
   exact 15-state layout. Matching outputs requires the state vector, `*_config`
   arrays, and Q/P0 yaml matrices to line up index-for-index. An 8-state filter
   breaks that comparison.
2. **One reusable core** for local + global filters and any future sensor combo.
   Add a sensor that measures `z`/`pitch`/`ax` later and the 15-state core handles
   it by flipping a config bit — no redesign.
3. **2D constraint makes the extras nearly free.** `_apply_2d_constraint()`
   (`ekf_core.py:199`) pins the 7 out-of-plane states to 0 with ~0 covariance
   each cycle, so they don't drift, add noise, or couple into live states. The
   filter *behaves* like an 8-state filter while *looking* 15-state; only cost is
   trivial extra compute (15x15 vs 8x8 at 50 Hz).

**When the minimal-state textbook answer wins instead:** tight compute/memory
(embedded, high rate), maximum clarity/auditability, or no external filter to
match. None apply to this project (50 Hz Python on a workstation, built for R-L
comparison + adaptive R).

---

### Q3: Explain the `__init__` lines setting `self.Q` and `self.P` with `reshape(15,15)`. The config defines them as flat 15x15; show how the reshaped Q/P look and which element maps to which state.

**A:** The YAML stores Q and P0 as a **flat 225-element list** (15x15), flattened
**row-major** (C order: row 0 left-to-right, then row 1, ...). ROS params can't
hold a 2D matrix. `reshape(STATE_DIM, STATE_DIM)` folds it back row by row:

```
flat index k -> matrix[row, col]   where  row = k // 15,  col = k % 15
```

Examples: k0->[0,0]=var(x); k1->[0,1]=cov(x,y); k15->[1,0]=cov(y,x);
k16->[1,1]=var(y); k224->[14,14]=var(az).

**Diagonal** `[i,i]` is at flat index `i*16`:
```
k0=var(x)  k16=var(y)  k32=var(z)  k48=var(roll)  k64=var(pitch)
k80=var(yaw)  k96=var(vx)  k112=var(vy)  k128=var(vz)  k144=var(vroll)
k160=var(vpitch)  k176=var(vyaw)  k192=var(ax)  k208=var(ay)  k224=var(az)
```
So the diagonal is exactly `s^2_x ... s^2_az` (user's intuition correct).
Off-diagonals are cross-covariances, normally 0 in config.

**Row-major example (3x3 to show the rule):**
```
flat: [1,0,0, 0,2,0, 0,0,3]  ->  [[1,0,0],
                                   [0,2,0],
                                   [0,0,3]]
```

**Two notes:**
1. `P` gets `.copy()` but `Q` does not — because `P` is mutated every cycle
   (predict/update overwrite `self.P`), so the copy prevents aliasing the
   original config list. `Q` is read-only (`F@P@F.T + Q*dt`), no copy needed.
2. Flatten is row-major, so a hand-written YAML matrix must be laid out
   row-by-row; to set an off-diagonal term use `k = row*15 + col`.

---

### Q4: What does `_enforce_symmetry()` do (simple terms)? And what is `Q*dt` — why multiply by dt, what does "discretized Q by dt" mean?

**A:**

**`_enforce_symmetry()` = `self.P = 0.5*(P + P.T)`.** A covariance matrix must be
symmetric (`P[i,j]==P[j,i]`: correlation of x,y equals y,x). The math produces a
symmetric result, but floating-point rounding makes mirrored entries drift apart
slightly (e.g. 0.30000001 vs 0.29999998). Over thousands of cycles these tiny
asymmetries accumulate and can destabilize the filter (gain blowup, non-PSD P,
NaNs). Averaging each mirrored pair `(P[i,j]+P[j,i])/2` — which `0.5*(P+P.T)`
does for the whole matrix at once — snaps P back to perfectly symmetric each
step. Standard cheap housekeeping.

**`Q*dt`.** `Q` is a noise *rate* (variance per second); `dt` is the seconds this
predict step covered; `Q*dt` is the noise *accumulated this step*. Model
uncertainty grows with time: long gap -> model drifts more -> add more noise;
tiny step -> add less. Example: Q_x = 0.05 /s. dt=0.02s adds 0.05*0.02=0.001;
dt=0.1s adds 0.005 (5x more for 5x the time). Without `*dt`, noise growth would
depend on loop rate (100 Hz would inject 2x vs 50 Hz for the same motion);
scaling by dt makes it rate-correct and loop-rate independent.

**"Discretized Q by dt".** Continuous-time process noise is a spectral density
(noise/second). The filter runs in discrete steps, so you must convert it to
"noise accumulated over one step of length dt" — that conversion is
discretization. The code uses the simplest first-order form `Q_d = Q_c * dt`,
fine at 50 Hz.

> Caveat: the exact discretization is `Q_d = integral_0^dt F(tau) Q_c F(tau)^T dtau`,
> giving dt/dt^2/dt^3 terms (classic const-accel Q block). The code uses simple
> `Q*dt` for transparency/stability — accurate enough at high rate, consistent
> with the package's "readable over optimal" philosophy. Upgrade this line if
> running at low rate or seeing odd covariance growth.

---

### Q5: Explain in simple terms what `_motion_model` and `_transition_jacobian` do in `ekf_core.py`.

**A:**

**`_motion_model(x, dt)` = "where will the robot be in `dt` seconds if it keeps
doing what it's doing?"** It's the physics / dead-reckoning step. Given the
current state `x` and a time step, it returns the predicted next state with basic
kinematics:

- **Position**: `xn[X:Z] += vel_world*dt + 0.5*acc_world*dt^2` (classic
  `s = ut + ½at²`).
- **Orientation**: `xn[ROLL:YAW] += vroll/vpitch/vyaw * dt`.
- **Velocity**: `xn[VX:VZ] += acc_body * dt`.

Key subtlety: velocity/accel are stored in the **body frame** (forward/left/up
from the robot), but position lives in the **world frame**. So it builds a
rotation matrix `R` from the current roll/pitch/yaw and rotates body velocity
into world velocity (`vel_world = R @ vel_body`) before adding to position.
"Driving 1 m/s forward" only becomes "+1 m east" once you know the heading. This
rotation (with `cos/sin(yaw)`) makes the prediction **nonlinear** — which is
exactly *why* the filter is "Extended."

**`_transition_jacobian(dt)` = "how sensitively does each output of the motion
model depend on each input?"** A standard KF needs a matrix `F` mapping a small
nudge in input state *j* to the change in output state *i* — a grid of partial
derivatives (the Jacobian). It's needed to push the **uncertainty** forward, not
just the state: the `P = F @ P @ F.T + Q*dt` line in `predict()`.

Because the model is nonlinear, there's no fixed `F` — it changes with the
current state and is recomputed every step. This code does it **numerically**
(finite differences):
1. Run the model normally → `f0`.
2. For each state `j`, nudge it by tiny `eps` (1e-6), re-run → `fj`.
3. Column `j` of `F` = `(fj - f0)/eps` (approx derivative).

So `F` is "rerun the motion model 15 times, tickling one input each time, and
measure the ripple." Readable and accurate enough at 50 Hz; an analytic Jacobian
would be faster but messier.

**One-line mental model:** `_motion_model` moves the robot's *best guess*
forward; `_transition_jacobian` provides the linear map needed to move the
robot's *uncertainty* forward alongside it.

---

### Q6: The sensor `*_config` arrays define which measurements are taken from each sensor for prediction/update — am I right? What's the importance, how is the config derived? My read: GPS→x,y; IMU→yaw,vyaw; odom→vx,vyaw. So x has GPS+odom, y only GPS, yaw both IMU+odom. So if GPS faults, y estimation breaks since nothing else feeds it? And how are these configs set up in the real world / for real robots?

**A:**

**"Defines what feeds prediction and update" — almost.** The `*_config` mask
controls the **update (correction)** step *only*. It does not select what feeds
prediction.

- **Prediction** always comes from the *motion model* (constant-velocity/accel
  kinematics) applied to the **whole** state, every cycle, regardless of sensors.
- **Update** is where measurements enter. Each `true` says "this sensor observes
  this state field; use it to correct the prediction."

So the config = "which state variables does this sensor directly observe."

**Per-field direct observations (the `true`s):**

| Field | GPS | IMU | Wheel odom |
|-------|-----|-----|-----------|
| x | ✅ | | |
| y | ✅ | | |
| yaw | | ✅ | |
| vx | | | ✅ |
| vyaw | | ✅ | ✅ |

Your table of *direct* observations is right. **The missing piece:** state
variables are *coupled through the motion model*, and that coupling is what
actually moves information between fields:

```
x_next   = x + vx*cos(yaw)*dt
y_next   = y + vx*sin(yaw)*dt
yaw_next = yaw + vyaw*dt
```

So although **nothing directly measures absolute y**, y is continuously
*predicted* from `vx` (odom) and `yaw` (IMU): "moving forward at 0.5 m/s pointing
north → y increasing."

**"If GPS faults, y breaks" — not immediately.** If GPS dies, y does **not**
instantly go unobservable. The filter **dead-reckons**: it keeps integrating `vx`
and `yaw` to predict x and y. What's lost is the *absolute correction*, so
dead-reckoning **drifts slowly** (small velocity/heading errors accumulate —
meters over minutes, not a catastrophic jump). GPS's job is to **bound** that
drift by periodically pinning absolute x/y. Note x and y are **equally**
dependent on GPS — the "x has odom too, y doesn't" distinction isn't real: odom
gives *vx*, which feeds *both* x and y prediction via the heading. (Studying this
degradation is exactly the project's purpose — adaptive R / fault injection.)

**How configs are derived (real world).** Principle: *fuse only what a sensor
physically and reliably measures; never fuse a derived/drifting quantity that
another sensor measures better.* Rules of thumb:

- **Wheel odometry** → fuse **velocities** (`vx`, `vyaw`), never absolute pose.
  Wheels slip and integrate error → absolute x/y/yaw drift unboundedly; velocity
  is instantaneous and trustworthy.
- **IMU** → fuse **yaw** (+ roll/pitch in 3D), **angular rates**, sometimes
  **linear accel**. Never IMU position (double-integrated accel = huge drift).
- **GPS** → fuse **absolute x/y(/z)** only. No reliable heading at low speed,
  noisy velocity → position only. Only drift-free absolute source outdoors.
- **Golden rule:** don't let two sensors fight over the same field unless both
  are genuinely good, and avoid fusing a quantity that's just an
  integrated/differentiated version of another's data (correlated errors →
  filter overconfidence).

**Typical real-robot setups:**

| Robot type | Sensors | Typically fused |
|------------|---------|-----------------|
| Outdoor mobile (Husky) | wheel odom + IMU + GPS (often RTK/dual-GPS) | odom: vx,vyaw · IMU: yaw,vyaw,accel · GPS: x,y(,z) — this setup |
| Indoor AMR | wheel odom + IMU + LiDAR (AMCL/SLAM) | odom+IMU continuous; LiDAR/map for absolute x,y,yaw (replaces GPS) |
| Drone/UAV | IMU + GPS + baro + optical flow + mag | IMU-driven predict; GPS x,y,z; baro z; mag yaw |
| Autonomous car | odom + IMU + RTK-GPS + LiDAR + cameras + radar | high-grade IMU+RTK pose; LiDAR/visual odom backup |

Common architecture (what this repo mirrors) is **two-stage**:
- **Local EKF** (`odom→base_footprint`): odom + IMU only. Smooth, drift-allowed,
  no jumps — good for control.
- **Global EKF** (`map→odom`): adds GPS for absolute, drift-corrected pose; may
  jump slightly on GPS correction.

This is the standard `robot_localization` pattern that `ekf_local.yaml` /
`ekf_global.yaml` deliberately replicate.

**TL;DR:** config = sensor→state-field mapping for the *update* step. Prediction
couples all states via the motion model, so odom `vx` + IMU `yaw` dead-reckon
x *and* y; GPS only bounds their drift. Losing GPS degrades x and y *gradually*
(drift), not instantly, and both equally.

---

### Q7: Confirm my mental model: `_motion_model` gives state prediction Xk from previous Xk-1; `_transition_jacobian` gives F, used to compute Pk (state covariance = how uncertain the prediction Xk is) from previous Pk-1, F, and Q (process covariance). Here Q is constant and P0 initial values are given. Correct?

**A:** Mostly correct. Confirmations + three refinements:

**Confirmed:**
- `_motion_model` propagates the **state**: `Xk = f(Xk-1, dt)`.
- `_transition_jacobian` produces **F**, which propagates the **covariance**:
  `Pk = F · Pk-1 · Fᵀ + Q·dt`.
- `Pk` (uncertainty of `Xk`) is derived from `Pk-1`, grown/rotated through `F`,
  plus added process noise.
- **Q** and **P0** are both supplied constant from config. ✅

**Refinements / corrections:**

1. **Name the two covariances distinctly.** **P** = *state/estimate* covariance
   ("how uncertain is my estimate of X"). **Q** = *process **noise*** covariance
   ("how much I distrust my own motion model per second"). The user called Q the
   "process covariance matrix" — precise name is process *noise* covariance; P is
   the one that's literally the state covariance.

2. **Q is constant, but applied as `Q·dt`.** The config Q is fixed, but each step
   adds `Q·dt` (line 83). Q is a noise *rate* (per second); `Q·dt` is noise
   accumulated over that step. So injected noise scales with timestep even though
   Q itself is constant. (See Q4.)

3. **F is NOT constant.** Because the motion model is nonlinear (body→world
   rotation), F is recomputed every cycle from the *current* state — that's the
   whole reason it's a Jacobian, not a fixed matrix. (Unlike Q, which is fixed.)

**Paired prediction step:**

| Step | State | Covariance |
|------|-------|------------|
| Predict | `Xk = f(Xk-1)` via `_motion_model` | `Pk = F·Pk-1·Fᵀ + Q·dt` via `_transition_jacobian` |

The motion model and Jacobian are the two outputs of the **same** prediction
step — one moves the guess, one moves the uncertainty, in lockstep.

---

### Q8: Explain `measurement_from_odom` in detail; what are z, H, R; what is `seed`; what is the Mahalanobis threshold?

**A:**

**1. `measurement_from_odom` (`ros_helpers.py:61`).** Translates a ROS
`nav_msgs/Odometry` message into the `(z, H, R)` triple `EkfCore.update()` needs.
The core knows nothing about ROS — this is the bridge.

Inputs: `msg` (Odometry: pose + twist + covariances), `config` (15-bool mask =
which fields this sensor may contribute), and `default_pose_cov` /
`default_twist_cov` fallbacks. Steps:
1. Reshape the two flat 36-element covariances to 6×6.
2. Extract values — quaternion → `quat_to_euler` → roll/pitch/yaw; build
   `pose_vals=[x,y,z,roll,pitch,yaw]` and `twist_vals=[vx,vy,vz,vroll,vpitch,vyaw]`.
3. Loop pose slots (config 0–5) then twist slots (config 6–11). For each `True`:
   append the value to `z`; append a **selector row** to H (length-15 zeros with a
   single `1.0` at that state's index); append variance `cov[k,k]` if positive
   else the default.
4. If nothing selected → return `None` (skip update). Else stack rows into `H`,
   variances onto diagonal of `R`.

For Husky odom (enables `vx`, `vyaw`):
```
z = [vx, vyaw]
H = [[..1 at idx6..], [..1 at idx11..]]   # selects vx, vyaw
R = diag(var_vx, var_vyaw)
```

**2. The (z, H, R) triple** — the standard Kalman *measurement* quantities:
- **z** = what the sensor actually read.
- **H** = map from the 15-state vector to what the sensor sees; `H@x` = predicted
  reading. Filter uses `innovation = z − H@x` (`ekf_core.py:154`). For direct
  observations H is just selector rows.
- **R** = measurement noise covariance = how much to trust the sensor. Large R →
  small correction; small R → big correction. **This R is what the project's
  "adaptive R" goal modulates.**

`update(z,H,R)` answers: "sensor says z, I predicted H@x; given my uncertainty P
and sensor uncertainty R, how much do I correct?"

**3. `seed` (`ekf_core.py:183`).** Initializes the state from the first absolute
measurement instead of all-zeros. `update()` refuses to run until `initialized`
is True (line 151). For each measurement, `seed` finds the observed state index
(`argmax` of the H row) and writes the value **straight into `self.x`** (no
covariance math — just set it), then sets `initialized=True`. Used in the global
EKF: first GPS fix defines the map origin (`ekf_global_node.py:79`,
`seed_on_first=True`) so the filter plants there instead of slewing from (0,0).
Local node seeds yaw from first IMU orientation (`ekf_node_base.py:128`).

**4. Mahalanobis threshold = outlier rejection gate.** Throws away measurements
too "surprising" to be real. On each measurement: innovation `= z − H@x`,
innovation covariance `S = H P Hᵀ + R`, and **NIS** (Normalized Innovation
Squared):
```
nis = innovationᵀ · S⁻¹ · innovation      (ekf_core.py:165)
```
= squared reading-vs-prediction distance **scaled by uncertainty** (that scaling
is what makes it "Mahalanobis," not plain Euclidean — a 2 m error is fine if very
uncertain, alarming if confident). If `nis > threshold²`, reject: `update()`
returns False without touching the state (lines 166–167). Guards against GPS
multipath jumps, encoder spikes, etc. Threshold is a chi-square-style cutoff
(e.g. 3 ≈ "3 sigma"); `0.0` means **disabled** — gate off unless a positive value
is set (`ekf_node_base.py:68–69`). Relevant to fault injection: gate on → injected
faults may be rejected; gate off → they hit the filter fully.
