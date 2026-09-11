# `aiasf_model` — Reliability MLP Baseline (T8)

The Phase-2 baseline model from `RELIABILITY_MODEL_DESIGN.md`. Given a 4.0 s
window of sensor behaviour it predicts **`log R̂` per sensor** — how many times
worse than nominal that sensor currently is — so the EKF can scale that
sensor's measurement-noise `R` before fusing it.

It is a *baseline*: hand-engineered window summaries → small MLP. Its job is to
establish the number the temporal model (1-layer GRU) must beat, sharing the
entire feature pipeline so the comparison isolates the architecture.

---

## 1. Why this is not an ament package

`torch` requires `numpy>=1.22`. The workspace runs on **numpy 1.21.5**, and
`pip install torch` into the ROS Python would upgrade numpy out from under
every ament package in the workspace — the hazard `aiasf_dataset/README.md` §2
documents for pandas. The trainer needs no `rclpy`, so isolation costs nothing:
this is a plain-Python package with a `pyproject.toml` and its own venv.

**Sourcing the ROS workspace breaks the venv.** `source install/setup.bash`
exports `PYTHONPATH`, and a venv does *not* override it — the ROS entries land
**ahead** of the venv's own `site-packages` and shadow the numpy torch was
built against. Every command below therefore runs under `env -u PYTHONPATH`,
and the entry points call `check_environment()` to fail loudly with that fix
rather than dying inside torch.

---

## 2. Setup

```bash
cd ~/works/tests/mtech/ros2_ws/src/aiasf/aiasf_model

python3 -m venv --without-pip .venv         # see the note below
curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
.venv/bin/python /tmp/get-pip.py

env -u PYTHONPATH .venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
env -u PYTHONPATH .venv/bin/pip install -e ".[test]"
```

Two notes on that sequence:

- **`--without-pip` + `get-pip.py`** because `python3-venv` (ensurepip) is not
  installed on this machine and installing it needs root. Bootstrapping pip
  into the venv avoids `sudo` entirely.
- **The CPU wheel index** is deliberate: there is no GPU here, and the CPU
  build is ~200 MB against ~800 MB for the CUDA one.
- **numpy is pinned `<2`** as well as `>=1.22`. torch is happy either side, but
  the pandas 1.5 wheels are compiled against the numpy 1.x C ABI and abort with
  `numpy.dtype size changed ... Expected 96 from C header, got 88` the moment
  torch's resolver pulls numpy 2.x in. 1.26.4 satisfies both.

`.venv/` is gitignored.

---

## 3. Input — T7's assembled dataset

Produced by `ros2 run aiasf_dataset assemble_dataset` (`aiasf_dataset/README.md`
§7). This package reads the contract rather than restating it:

| File | What it supplies |
|---|---|
| `dataset_manifest.json` | `input_dim`, `feature_columns`, `label_columns`, `mask_columns`, `sensors` |
| `standardization.json` | train-split μ/σ, with `present_*` listed as passthrough |
| `train/val/test.csv` | rows in **raw** units, so they stay inspectable |

**Columns are selected by name, never positionally.** The split CSVs carry ~287
columns for 64 features — meta, identifiers, `fault_*` and the labels sit
alongside them — so positional slicing would pull in `excluded_raw_cov_*`, the
injector's own covariance that `PROJECT_PLAN.md` §2.2 calls the cheat.
`config.DatasetContract` asserts that no §2.3-forbidden column ever appears in
the feature list.

The split is **not** made here. `aiasf_dataset/splits.py` already partitioned by
whole run, holding out unseen fault magnitudes; consecutive ticks share ~95 % of
their window, so re-partitioning by row would leak almost perfectly.

---

## 4. Usage

```bash
env -u PYTHONPATH .venv/bin/python -m aiasf_model.train \
    --dataset ~/datasets/assembled/ekf_local__int \
    --out ~/models/ekf_local__int__mlp

env -u PYTHONPATH .venv/bin/python -m aiasf_model.evaluate \
    --dataset ~/datasets/assembled/ekf_local__int \
    --checkpoint ~/models/ekf_local__int__mlp/checkpoint.pt
```

`train.py` writes four files, and **all four are required to deploy**:

| File | Why |
|---|---|
| `checkpoint.pt` | weights + `in_dim` + `sensors` + hyperparameters |
| `train_config.json` | full config, per-epoch history, elapsed time |
| `standardization.json` | copied from the dataset — §2.5 requires an EKF at inference to apply the *identical* transform |
| `columns.json` | the resolved column lists, in order |

A checkpoint without the last two is re-trainable but not deployable.

---

## 5. Module map

| Module | Contents |
|---|---|
| `config.py` | `TrainConfig` (§4 width/depth/dropout are config, not constants), `DatasetContract` + the §2.3 leakage guard |
| `model.py` | `ReliabilityMLP` — shared trunk, one linear-output head per sensor |
| `loss.py` | `masked_huber` — §4.2 |
| `data.py` | CSV → standardized `(x, y, mask)` tensors |
| `train.py` | AdamW + cosine/warmup + early stopping |
| `evaluate.py` | per-sensor MAE/RMSE vs predict-the-train-median |
| `inference.py` | `log R̂ → w → R_eff`, kept **outside** the model |

Three design points that are load-bearing rather than incidental:

- **The shared trunk is the novelty claim** (§4.1). `xcheck_odom_yawrate_minus_gyro_z`
  says the wheel-implied yaw rate and the gyro disagree, but not *which* is
  lying. Resolving that needs both sensors' features at once, and a per-sensor
  model is architecturally incapable of it.
- **The output layer is linear, unbounded, unclamped** (§3.2). Regressing the
  weight `w` directly would put 77.6 % of wheel rows at the floor; clipping
  happens at inference instead.
- **The `w`/`R_eff` mapping lives outside the model** (§5). `PROJECT_PLAN.md`
  §4.3 keeps three candidate mappings as a comparable component; training on
  `log R` keeps all three drop-in against the same weights with no retraining.

### The masking trap

A NaN label paired with `mask = 0` still poisons autograd — `0 * NaN` is NaN,
not 0. `data.py` substitutes zeros before the tensor is built, `loss.py`
re-substitutes defensively, and both paths are pinned by tests. A NaN reaching
the optimizer surfaces as a silently dead model many epochs later.

The loss mask (`label_mask_*`) and the presence mask (`present_*`) are
deliberately separate tensors: a sensor can be present in the features and
still have an unusable label.

---

## 6. Tests

```bash
cd ~/works/tests/mtech/ros2_ws/src/aiasf/aiasf_model
env -u PYTHONPATH .venv/bin/python -m pytest -q      # 40 tests
```

Run pytest **from this directory**. At the workspace root the `aiasf_model/`
project directory shadows the installed `aiasf_model` package as a namespace
package, and every import fails with a confusing "unknown location".

Covers the three the execution plan names — output shape per head, masked loss
ignores a NaN head, overfit-10-batches — plus the standardization/passthrough
contract, the §2.3 leakage guard, the inference mapping, seed reproducibility,
and the PYTHONPATH shadowing guard.

---

## 7. Status

Code and tests are complete. **The trained numbers so far are plumbing
evidence, not a result** — see `MVP_EXECUTION_PLAN.md` T9. The 16 runs
currently on disk are far short of the ~54 the matrix plans, and only
`ekf_local`/`int` assembles coherently today.
