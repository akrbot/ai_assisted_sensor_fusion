# Reliability Model Design — MLP Baseline

> **Status:** Design frozen for the architecture and I/O contract; three
> decisions remain open (§7). This is the Phase 2 baseline model from
> `PROJECT_PLAN.md` §5 — the number that must exist before the GRU (§7A.3) is
> worth building. Written against the real exporter output, not from theory:
> every number in §6 was measured from `aiasf_dataset`'s first successful run.
>
> **Last updated:** 2026-09-10

Related: `PROJECT_PLAN.md` §7A.2 (what's expected of the model), §7A.3
(architecture decision), §4.3 (reliability → R mapping), §2.4 (novelty claim).
Related code: `aiasf_dataset/aiasf_dataset/{export_run,label_computation,
feature_extraction}.py`, `kalmanfilters/config/ekf_{local,global}.yaml`.

---

## 1. What this model is for

Given a 4.0 s window of sensor behaviour, predict **how wrong each sensor
currently is**, so the EKF can scale that sensor's measurement-noise `R` before
fusing it. The model never sees ground truth at inference, and never sees the
sensor's own self-reported covariance at any point — that field is written by
the fault injectors and is the "cheat" (`PROJECT_PLAN.md` §2.2).

It is a *baseline*: hand-engineered window summaries → small MLP. Its job is to
establish the number that the temporal model (1-layer GRU, §7A.3) must beat. It
deliberately shares the entire feature pipeline with that model, so the
comparison isolates the temporal architecture rather than the features.

---

## 2. Input contract

### 2.1 The pivot (required)

The exporter writes **one row per `(tick, sensor_id)`**, and each row is sparse:
an `odom0` row has only `wheel_*` features populated, `imu_*` are `NaN`, and
vice versa. The model needs all sensors at once (§3.2), so the dataset
assembler must **pivot to one row per tick**.

Verified on `run001` (local config, 518 rows): wheel and IMU emit rows at
exactly the same 259 ticks — 259 shared, 0 wheel-only, 0 IMU-only — so the
pivot is clean and loses nothing. The `xcheck_*` columns are already duplicated
onto both sensors' rows (they are global, not per-sensor), so the pivot must
de-duplicate them rather than suffixing them per sensor.

### 2.2 Input vector

| Block | Dims (local) | Dims (global) | Contents |
|---|---|---|---|
| wheel (`odom0`) | 30 | 30 | 2 components (`vx`, `vyaw`) × 15 |
| imu (`imu0`) | 30 | 30 | 2 components (`yaw`, `vyaw`) × 15 |
| gps (`odom1`) | — | 30 | 2 components (`x`, `y`) × 15 |
| cross-sensor | 2 | 2 | `xcheck_odom_yawrate_minus_gyro_z_{mean,var}` |
| presence mask | 2 | 3 | one bit per sensor (§2.4) |
| **total** | **64** | **95** | |

Component counts come from the `*_config` arrays in
`kalmanfilters/config/ekf_{local,global}.yaml`; the input width is derived from
the config, never hard-coded.

The 15 features per component, exactly as emitted by
`feature_extraction.SlidingWindowFeaturizer`:

```
mean  var  min  max  range
jerk_mean_abs  jerk_max_abs  accel_mean_abs
stuck_flag  time_since_last  worst_gap  gap_flag  arrival_rate
nu_mean  nu_var
```

### 2.3 Never an input

| Columns | Why excluded |
|---|---|
| `excluded_raw_cov_*` | The injector's own covariance — the cheat (§2.2). |
| `diag_var_*` | `Var(residual)`, blind to bias by construction. Analysis only. |
| `fault_*` | The ground-truth fault schedule. Evaluation/stratification only. |
| `label_*`, `w_label_*` | Targets. |
| `tick`, `stamp`, `sensor_id` | Identifiers. `stamp` especially — it would leak scenario identity. |

### 2.4 Missing sensors

A dropout longer than the 4.0 s window means that sensor emits **no row at that
tick at all**, so after the pivot its whole feature block is `NaN`. Handle it as
zero-fill plus a presence bit — never impute a plausible-looking value. Dropout
is one of the injected fault types, so this path is exercised, not hypothetical.

The presence bits are part of the input vector but are excluded from
standardization (they are already 0/1).

### 2.5 Standardization

Per-feature z-score, with `μ`/`σ` fit on the **training split only** and frozen
for val/test and for deployment. Persist them next to the weights — an EKF
running this model at inference must apply the identical transform.

---

## 3. Output contract

### 3.1 Heads

One head per sensor, each regressing `log R̂` for that sensor:

```
local :  ŷ = [ log R̂_wheel , log R̂_imu ]
global:  ŷ = [ log R̂_wheel , log R̂_imu , log R̂_gps ]
```

Target is `log(label_R_win_<sensor>)` — the **combined per-sensor** scalar
(`label_R_win_wheel`, `label_R_win_imu`), not the per-component labels.

**The target is a dimensionless ratio, and this matters.** `export_run.py`
normalizes each component's squared residual by that component's own `R_base`
*before* pooling them into the combined label. So the target is
"how many times worse than nominal is this sensor," not an absolute variance:

- `log R̂ = 0` → exactly as noisy as its nominal `R_base`
- `log R̂ > 0` → worse than nominal
- `log R̂ < 0` → better than nominal

This is what makes a single shared trunk legitimate across sensors whose
measurements live in different physical units (GPS m² vs IMU rad²), and it makes
the heads directly comparable to each other.

### 3.2 Why log R and not the weight `w`

`PROJECT_PLAN.md` §7A.2 argues that training on `w` compresses exactly the
large-R region where the signal matters most. Measured on `run001`, that is not
a theoretical concern — it is the dominant behaviour of the label:

| Sensor | `w` at floor (0.05) | `w` at ceiling (1.0) | carries gradient |
|---|---|---|---|
| wheel | **77.6 %** | 16.2 % | ~6 % |
| imu | **54.1 %** | 22.0 % | ~24 % |

Regressing `w` directly would train the wheel head on ~6 % of its data. Settled:
train on `log R`, convert to `w` only at inference (§4).

Output layer is **linear** — no activation, no clamping. The log space is
unbounded by design; squashing the output would reintroduce the same saturation
this decision exists to avoid.

---

## 4. Architecture

```
x ∈ R⁶⁴                         (62 features + 2 presence bits; 95 for global)
 │
 ├─ standardize (train-split μ/σ; mask bits passed through)
 │
 ├─ Linear(64 → 128) → LayerNorm → ReLU → Dropout(0.1)      ┐
 ├─ Linear(128 → 128) → LayerNorm → ReLU → Dropout(0.1)     ┘  shared trunk
 │
 ├─ h ∈ R¹²⁸
 │
 ├──→ head_wheel : Linear(128 → 64) → ReLU → Linear(64 → 1) → log R̂_wheel
 ├──→ head_imu   : Linear(128 → 64) → ReLU → Linear(64 → 1) → log R̂_imu
 └──→ head_gps   : (global config only)                     → log R̂_gps
```

≈ **42.0 k** parameters for the 2-head local config, ≈ **54.3 k** for the 3-head
global config.

Width, depth and dropout are **config values, not constants** — 128×2 is the
right order for a training set in the tens of thousands of windows
(`PROJECT_PLAN.md` §7A.1), but the final size should be re-checked once the run
matrix exists (§8).

### 4.1 Why a shared trunk with separate heads

Not two independent per-sensor models. The cross-sensor features are only
informative *jointly*: `xcheck_odom_yawrate_minus_gyro_z` says the wheel-implied
yaw rate and the gyro disagree, but not **which** of the two is lying. Resolving
that requires seeing both sensors' own signal features simultaneously — a
per-sensor model is architecturally incapable of it.

That disambiguation is the defensible-novelty claim in `PROJECT_PLAN.md` §2.4.
The shared trunk is the structural commitment to it, which is also why the
cross-sensor features must not be dropped under time pressure.

### 4.2 Loss

Masked Huber (smooth L1) on the log target:

```
L = Σ_s  m_s · Huber_δ(ŷ_s − y_s)  /  Σ_s m_s        δ = 1.0 (log units)
```

- **Masked** — `m_s = 0` when that sensor's label is `NaN` at that tick.
  `label_computation.windowed_mse_label` returns `NaN` when zero residual
  samples fell in the window (a dropout longer than 4 s), and that is a genuine
  "no label," not a zero. Never impute it; drop the head's contribution.
  The presence mask (§2.4) and the loss mask are related but not identical —
  a sensor can be present in the features and still have an unusable label.
- **Huber, not MSE** — the log labels carry a heavy lower tail (§6). Huber caps
  the gradient contribution of those outliers instead of letting them dominate.

### 4.3 Training setup

| Item | Value | Note |
|---|---|---|
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 | |
| Batch size | 256 | |
| Schedule | cosine decay, 10 % warmup | |
| Early stopping | on val loss, patience 20 epochs | |
| Split | **by whole run/scenario**, never by row | see below |
| Seeds | fixed, reported | `PROJECT_PLAN.md` §6 |

**Split discipline.** Consecutive ticks share ~95 % of their 4.0 s window
(stride is 0.2 s), so a random row-wise split leaks almost perfectly between
train and test. Split at the **run** level, and — per `PROJECT_PLAN.md` §6 —
hold out unseen fault *types and magnitudes*, not just unseen time.

---

## 5. Inference path (model → `R_eff`)

```
ratio = exp(ŷ_s)                                   dimensionless, vs nominal
w_s   = clip(1 / ratio, w_min = 0.05, 1.0)         mirrors reliability_weight_from_label(·, R_base=1.0)
R_eff = R_base / w_s                               §4.3 linear inverse
```

The `w` clip and the `R_eff` mapping live **outside** the model. `PROJECT_PLAN.md`
§4.3 keeps three candidate mappings (linear inverse, exponential, gating) as a
tunable, comparable component — training on `log R` means all three are drop-in
at inference against the *same* trained weights, with no retraining. That
decoupling is the point of §7A.2's target choice and must be preserved.

---

## 6. Measured properties of the labels

All measured on `run001` — a single ~52 s local-config run, 259 windows per
sensor, fault injectors running at baseline with no dashboard-injected fault.
Small and not representative; recorded here as the evidence behind §3.2 and §7.

### 6.1 Scale

| Label | min | median | max |
|---|---|---|---|
| `label_R_win_wheel` | 1.90e-12 | 156.2 | 330.8 |
| `label_R_win_imu` | 4.17e-04 | 22.07 | 714.8 |

Median ~156× nominal for wheel is not necessarily wrong — the recorded topics
are the *noisy* variants, and `R_base` comes from the EKF config's nominal
values. But it should be re-checked against a genuinely clean recording before
anyone reads it as a fault signal.

### 6.2 The stationary degeneracy — open issue

The log labels are **bimodal, and the split is motion, not sensor health**:

| wheel rows | count | median `log R` |
|---|---|---|
| moving (`abs(vx_mean) > 0.05`) | 215 | **+5.17** |
| stationary (`≤ 0.05`) | 44 | **−26.91** |

`corr(abs(vx), log R) = 0.77`. The extreme-low rows are the robot parked at the
start of the run (`vx = 3e-6`, label `1.9e-12`).

This is not a bug — it is inherent to an error-derived label. A parked wheel
encoder reports 0, truth is 0, residual is 0, so it scores as flawlessly
reliable.

**Why it matters for the model.** A stuck-at-zero encoder is
*feature-identical* whether the robot is parked or moving — `stuck_flag` set,
`var` 0, `mean` 0 — but the label is "perfect" in one case and "catastrophic"
in the other. That is contradictory supervision from near-identical inputs, and
stuck-at-zero is among the faults the model most needs to catch. The only
disambiguating signal available at inference is the cross-sensor block (the IMU
reports rotation while odom reports nothing), which is a second, independent
argument for §4.1's shared trunk.

Resolution is Decision 1 in §7.

---

## 7. Open decisions

| # | Decision | Options | Recommendation |
|---|---|---|---|
| 1 | **Stationary/degenerate labels** (§6.2) | (a) floor the ratio, e.g. `y = log(max(ratio, 1.0))` — "cannot be better than nominal"; (b) drop stationary windows from training; (c) leave as-is and rely on Huber | **(a) — RESOLVED 2026-09-10.** Implemented in `label_computation.floor_reliability_ratio`/`log_reliability_target`, wired into `export_run.py` as the new `log_label_R_win_<sensor>` column (the actual training target; `label_R_win_<sensor>`/`w_label_<sensor>` are unchanged, kept for analysis). (b) remains available as a future ablation via a row filter on `abs(vx_mean) > threshold`, not yet implemented. |
| 2 | **EKF-internals features** (`nu_mean`, `nu_var`) | include / exclude | **RESOLVED 2026-09-10 — config flag, train both.** `export_run.py` takes `--include-filter-internals`/`--no-include-filter-internals` (default: included, i.e. current behaviour); the choice is persisted in the CSV's `.manifest.json` under `run_config` so the dataset assembler and training script can tell a signal-only export apart from a with-filter-internals one. Each bag should be exported twice (once per flag value) once the scenario matrix exists, to produce the two comparable training sets `PROJECT_PLAN.md` §7 Q4 calls for. |
| 3 | **Head granularity** | per-sensor combined label / per-component labels | **Per-sensor**, per §7A.2 — it is what `R_eff` consumes. The exporter emits both, so per-component stays available as a later refinement (§7 Q2's "per-measurement weight"). |

Decision 1 changes what the model is asked to predict and should be settled
before any training code is written.

---

## 8. Blocked on data (does not block this design)

- **Normalization statistics** — need the assembled training split.
- **Capacity** — whether 128×2 is right depends on final dataset size. Currently
  one run, 259 windows per sensor, against a plan target in the tens of
  thousands (§7A.1). Parameterized, so this is a config change.
- **Fault coverage / label balance** — `run001` has no injected fault at all
  (`fault_state` group is empty: `fault_web` was not driving `/fault_state`).
  Nothing about detection latency, false-positive rate or weight calibration
  (`PROJECT_PLAN.md` §6) can be validated until the run matrix exists.

---

## 9. Build order

> **Sequencing, dependencies and task breakdown: `MVP_EXECUTION_PLAN.md`.**
> Note the correction recorded there: step 2 does *not* gate data collection.
> The assembler consumes the exporter's frozen CSV schema, so it is parallel
> work — what actually gates collection is the not-yet-built **scenario
> runner** (`PROJECT_PLAN.md` §10.5).

1. Settle Decision 1 (§7).
2. **Dataset assembler** — pivot (§2.1), concatenate runs, run-level split
   (§4.3), persist `μ`/`σ` and the resolved feature/label column lists.
   **Built 2026-09-11** as `aiasf_dataset/assemble.py` + `splits.py` +
   `standardize.py`; usage in `aiasf_dataset/README.md` §7.
3. **MLP baseline** — this document. **Built 2026-09-11** as the
   `aiasf_model/` package (`model.py`, `loss.py`, `data.py`, `train.py`,
   `evaluate.py`, `inference.py`), plain-Python in its own venv; usage in
   `aiasf_model/README.md`. 41,986 parameters for the 2-head local config,
   against §4's predicted ~42.0 k. §8's capacity question is still open —
   it needs the run matrix, not more code.
4. Offline eval: detection latency, FPR, weight calibration, generalization to
   unseen fault magnitudes (`PROJECT_PLAN.md` §5 Phase 2).
5. GRU (§7A.3), reusing the same assembler, split, loss and inference path so
   the comparison isolates the architecture.

---

## Changelog

- **2026-09-11** — §9 step 3 built as `aiasf_model/` (`MVP_EXECUTION_PLAN.md`
  T8). The architecture in §4 was implemented verbatim and needed no revision;
  §3.2's linear unclamped output and §5's outside-the-model mapping are both
  pinned by tests. Two clarifications the implementation forced:
  §4.2's "never impute" needs the NaN *substituted* before the target tensor is
  built, not merely masked — `0 * NaN` is NaN, so a masked-out NaN label still
  poisons the backward pass; and §2.3's exclusion list is now an assertion on
  the resolved `feature_columns`, because the assembled split CSVs carry all
  the forbidden columns alongside the features (287 columns for 64 features).
  §8 remains open: the capacity question needs the run matrix.
  Early smoke training on the 16 runs available gives 19 % of `w` at the floor
  against §3.2's measured 77.6 % for regressing `w` directly, which is the
  Decision-1 flooring and the log target behaving as §3.2 argued — on a small,
  not-yet-representative sample.

- **2026-09-10** — Added `MVP_EXECUTION_PLAN.md` and pointed §9 at it. It
  corrects the build order's implied dependency (the assembler is parallel to
  data collection, not upstream of it) and flags that `R_base` is currently
  running on `ekf_replay.py`'s hardcoded fallbacks — the likely explanation for
  §6.1's median ~156× nominal and §3.2's 77.6 %-at-floor, which §6.1 already
  marked as needing a re-check.
- **2026-09-10** — Resolved Decision 2 (config flag, train both). Added
  `export_run.py --include-filter-internals`/`--no-include-filter-internals`
  (threads through to `SlidingWindowFeaturizer.features_at`'s `held_nu` arg),
  persisted the chosen value in the CSV manifest's new `run_config` block.
  Also fixed a `csv_writer.classify_columns` bug found while wiring this in:
  the new `log_label_R_win_<sensor>` column (Decision 1) was falling through
  to the `features` group instead of `labels` because it didn't match the
  `label_R__`/`w_label_` prefixes — now matched explicitly.
- **2026-09-10** — Resolved Decision 1 (option a, floor the ratio at 1.0
  before the log). Added `label_computation.floor_reliability_ratio` /
  `log_reliability_target` plus regression tests, and a new
  `log_label_R_win_<sensor>` column in `export_run.py`'s output — the actual
  MLP/GRU training target. Existing `label_R_win_*`/`w_label_*` columns are
  unchanged (kept for analysis).
- **2026-09-10** — Initial design. Architecture and I/O contract frozen;
  Decisions 1–3 opened. Label properties in §6 measured from the first
  successful `aiasf_dataset` export (`run001`).
