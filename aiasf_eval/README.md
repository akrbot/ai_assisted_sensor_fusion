# aiasf_eval — localisation comparison and detection metrics

Plain scripts (not an ament package; `COLCON_IGNORE`). They produce the results of report
Section 8.5 (standard `robot_localization` EKF vs AI-assisted EKF) and the detection metrics of
Section 8.4.

Two Python environments are involved, as everywhere in this repo:
- **venv** (`aiasf_model/.venv`, torch): `predict_weights.py`, `detection_metrics.py`. Run with
  `env -u PYTHONPATH` so the ROS python path does not leak in.
- **ROS python** (`source install/setup.bash`): `replay_custom.py`, `run_rl.py`, `analyze.py`.

## Reproduce

```bash
# 1. record the 16-run evaluation matrix (≈57 min; seeds disjoint from training)
ros2 run aiasf_scenarios run_matrix \
    --matrix src/aiasf/aiasf_scenarios/config/matrix_eval_localization.yaml \
    --bag-root ~/bags_eval --dataset-root ~/datasets_eval --force-kill-gazebo

# 2. per run: weights -> custom EKF replay -> robot_localization replay (both heading modes)
aiasf_eval/process_run.sh ~/bags_eval/<run> ~/datasets_eval <ros_domain_id>
#    (pilot L3 test runs: process_run.sh ~/bags/<run> ~/datasets <id>)

# 3. metrics, tables, figures
python3 aiasf_eval/analyze.py --figdir <dir> --case <run>:local ...

# detection metrics (test split of the pilot dataset)
env -u PYTHONPATH aiasf_model/.venv/bin/python aiasf_eval/detection_metrics.py
```

Outputs land in `~/eval_loc/` (`weights/`, `traj_{rate,abs}/`, `results/metrics_*.csv`).

## What each filter is

| key | filter |
|---|---|
| `rl_local`, `rl_global` | `robot_localization` `ekf_node`, husky_bringup `ekf_noisy.yaml` / `ekf_global_noisy.yaml`, bag played with `--clock` at 2× |
| `cl_fixed`, `cg_fixed` | custom `EkfCore`, message covariances (no AI) |
| `cl_aigate`, `cg_aigate` | **AI-assisted**: gate a sensor when ensemble weight `w < 0.2`; never gate a sole-source state (local wheel vx; IMU yaw when fused) |
| `cl_ailin`, `cg_ailin` | ablation: `R / w` (linear-inverse) on message covariances |
| `cl_rbaseai`, `cg_rbaseai` | ablation: calibrated motion-conditioned `R_base(ω) / w` |

`--heading rate` (main experiment) turns off IMU absolute yaw in every filter: Gazebo's IMU
orientation is not touched by the injected gyro faults, so fusing it hides them. `--heading abs`
keeps the configs as they are.

Model weights come from the 5-seed ensemble in `~/models/pilot_eval/mlp/seed*` (the same one
behind the slide-27 MAE table); its filter-internal features come from the exporter's fixed-R EKF
replay, i.e. a reference ("monitor") EKF running alongside. Every window ends at its tick, so the
weights are causal.

`pilot_eval/` holds the scripts that produced the slide-27 baselines/ablation and the signal audit
(originally only in `~/models/pilot_eval/`).
