#!/usr/bin/env bash
# Full localisation-comparison pipeline for ONE recorded run.
#   process_run.sh <bag_dir> <dataset_dir> <ros_domain_id>
# Writes ~/eval_loc/{weights,traj_abs,traj_rate}/<run>*.csv; skips finished steps.

BAG="$1"; DS="$2"; DOM="$3"
RUN=$(basename "$BAG")
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=~/eval_loc
mkdir -p $OUT/weights $OUT/traj_abs $OUT/traj_rate $OUT/logs
LOG=$OUT/logs/$RUN.log
source ~/works/tests/mtech/ros2_ws/install/setup.bash
set -u

W=$OUT/weights/$RUN.csv
if [ ! -s "$W" ]; then
  env -u PYTHONPATH "$HERE/../aiasf_model/.venv/bin/python" "$HERE/predict_weights.py" \
      --csv "$DS/${RUN}__ekf_local__int.csv" --out "$W" >> "$LOG" 2>&1 || { echo "$RUN: weights FAILED"; exit 1; }
fi
for M in rate abs; do
  [ -s $OUT/traj_$M/${RUN}__custom.csv ] || \
    python3 "$HERE/replay_custom.py" --heading $M --bag "$BAG" --weights "$W" \
        --out $OUT/traj_$M/${RUN}__custom.csv >> "$LOG" 2>&1 || echo "$RUN: custom $M FAILED"
  [ -s $OUT/traj_$M/${RUN}__rl.csv ] || \
    python3 "$HERE/run_rl.py" --heading $M --bag "$BAG" --domain "$DOM" \
        --out $OUT/traj_$M/${RUN}__rl.csv >> "$LOG" 2>&1 || echo "$RUN: rl $M FAILED"
done
echo "$RUN: done"
