#!/usr/bin/env python3
"""CLI: turn one recorded rosbag into one training-ready CSV
(PROJECT_PLAN.md §9/§10). See aiasf_dataset/README or the plan file for the
full design; this module is the orchestrator that wires the other modules
together — it does not itself implement label/feature math.

    ros2 run aiasf_dataset export_bag_to_csv \\
        --bag ~/bags/run001 --out ~/datasets/run001.csv \\
        --ekf-config <path-to-ekf_local.yaml-or-ekf_global.yaml> \\
        --robot-name husky [--window-sec 4.0] [--stride-ticks 10] [--rate-hz 50.0]
"""

import argparse

import numpy as np
import pandas as pd

from kalmanfilters import ros_helpers as rh
from kalmanfilters.ekf_core import (
    X, Y, Z, ROLL, PITCH, YAW, VX, VY, VZ, VROLL, VPITCH, VYAW, AX, AY, AZ,
)

from . import bag_reader
from . import ekf_replay
from . import fault_state as fault_state_mod
from . import label_computation as lc
from .csv_writer import write_run_csv
from .r_base_model import RBaseModel
from .feature_extraction import (
    RATE_HZ, WINDOW, STRIDE, build_timeline, zoh_resample, zoh_index,
    SlidingWindowFeaturizer,
)
from .truth_interpolation import GroundTruthTrack

GROUND_TRUTH_TOPIC = '/gazebo/model_states'
FAULT_STATE_TOPIC = '/fault_state'

_STATE_NAMES = {
    X: 'x', Y: 'y', Z: 'z', ROLL: 'roll', PITCH: 'pitch', YAW: 'yaw',
    VX: 'vx', VY: 'vy', VZ: 'vz', VROLL: 'vroll', VPITCH: 'vpitch', VYAW: 'vyaw',
    AX: 'ax', AY: 'ay', AZ: 'az',
}
_POSE_IDX = [X, Y, Z, ROLL, PITCH, YAW]
_TWIST_IDX = [VX, VY, VZ, VROLL, VPITCH, VYAW]
_ACCEL_IDX = [AX, AY, AZ]

# Nominal native publish rates (R_MATRIX_AND_AI_NOTES.md §3: "wheel ~500 Hz,
# IMU 100, GPS 10") — used only for the gap/dropout-detection threshold.
_NOMINAL_PERIOD = {'odom0': 1.0 / 500.0, 'imu0': 1.0 / 100.0, 'odom1': 1.0 / 10.0}
_SENSOR_NAME = {'odom0': 'wheel', 'imu0': 'imu', 'odom1': 'gps'}
_R_BASE_KEY = {'pose': 'pose', 'twist': 'twist', 'orient': 'orient',
               'avel': 'avel', 'accel': 'accel'}


def enumerate_components(config, kind):
    """Mirror ros_helpers.measurement_from_odom/imu's exact iteration order,
    so component names line up 1:1 with the z/H/nu arrays those functions
    (and ekf_replay, which calls the same functions) produce."""
    out = []
    if kind == 'odom':
        for k in range(6):
            if config[k]:
                out.append((_STATE_NAMES[_POSE_IDX[k]], _POSE_IDX[k], 'pose'))
        for k in range(6):
            if config[6 + k]:
                out.append((_STATE_NAMES[_TWIST_IDX[k]], _TWIST_IDX[k], 'twist'))
    else:
        for k in range(3):
            if config[3 + k]:
                out.append((_STATE_NAMES[_POSE_IDX[3 + k]], _POSE_IDX[3 + k], 'orient'))
        for k in range(3):
            if config[9 + k]:
                out.append((_STATE_NAMES[_TWIST_IDX[3 + k]], _TWIST_IDX[3 + k], 'avel'))
        for k in range(3):
            if config[12 + k]:
                out.append((_STATE_NAMES[_ACCEL_IDX[k]], _ACCEL_IDX[k], 'accel'))
    return out


def _raw_covariance_diag(msg, kind, state_index):
    """The sensor's OWN self-reported covariance for one component — logged
    as an `excluded_raw_cov_*` analysis-only column, never a training
    feature (PROJECT_PLAN.md §2.2/§10.2's explicit exclusion)."""
    if kind == 'odom':
        if state_index in _POSE_IDX:
            k = _POSE_IDX.index(state_index)
            return float(np.array(msg.pose.covariance).reshape(6, 6)[k, k])
        k = _TWIST_IDX.index(state_index)
        return float(np.array(msg.twist.covariance).reshape(6, 6)[k, k])
    if state_index in _POSE_IDX:
        k = _POSE_IDX.index(state_index) - 3
        return float(np.array(msg.orientation_covariance).reshape(3, 3)[k, k])
    if state_index in _TWIST_IDX:
        k = _TWIST_IDX.index(state_index) - 3
        return float(np.array(msg.angular_velocity_covariance).reshape(3, 3)[k, k])
    k = _ACCEL_IDX.index(state_index)
    return float(np.array(msg.linear_acceleration_covariance).reshape(3, 3)[k, k])


def _sensor_definitions(params):
    sensors = [
        {'sensor_id': 'odom0', 'kind': 'odom', 'topic': params['odom0'],
         'config': list(params['odom0_config'])},
        {'sensor_id': 'imu0', 'kind': 'imu', 'topic': params['imu0'],
         'config': list(params['imu0_config'])},
    ]
    if 'odom1' in params:
        sensors.append({'sensor_id': 'odom1', 'kind': 'odom',
                         'topic': params['odom1'],
                         'config': list(params['odom1_config'])})
    return sensors


def run_export(bag_path, out_path, ekf_yaml_path, robot_name='husky',
                window_sec=4.0, stride_ticks=STRIDE, rate_hz=RATE_HZ,
                include_filter_internals=True, r_base_model=None):
    params = ekf_replay.load_ekf_params(ekf_yaml_path)
    covs = ekf_replay.default_covariances(params)
    sensors = _sensor_definitions(params)
    window = int(round(window_sec * rate_hz))

    topic_config = {s['topic']: {'sensor_id': s['sensor_id'], 'kind': s['kind']}
                    for s in sensors}
    sensor_topics = [s['topic'] for s in sensors]

    raw = bag_reader.read_all_messages(
        bag_path, [GROUND_TRUTH_TOPIC, FAULT_STATE_TOPIC] + sensor_topics)

    if not raw.get(GROUND_TRUTH_TOPIC):
        raise RuntimeError(
            f"no {GROUND_TRUTH_TOPIC} messages in {bag_path} — ground truth "
            "is required for label computation")
    gt_track = GroundTruthTrack(raw[GROUND_TRUTH_TOPIC], robot_name=robot_name)

    resolved_sensor_msgs = {
        topic: bag_reader.with_header_stamps(raw[topic]) for topic in sensor_topics
    }
    for s in sensors:
        if not resolved_sensor_msgs[s['topic']]:
            raise RuntimeError(
                f"no messages found on {s['topic']} ({s['sensor_id']}) in {bag_path}")

    replay_records = ekf_replay.replay_ekf(
        resolved_sensor_msgs, ekf_yaml_path, topic_config)
    records_by_sensor_stamp = {}
    for r in replay_records:
        records_by_sensor_stamp.setdefault(r.sensor_id, {})[r.stamp] = r

    # Per (sensor, component): parallel arrays of stamp / raw z / residual /
    # innovation (NaN where no matching EKF-internals record) / raw self-
    # reported covariance (analysis-only).
    per_component = {}   # (sensor_id, comp_name) -> dict of lists
    for s in sensors:
        sensor_id, kind, config = s['sensor_id'], s['kind'], s['config']
        components = enumerate_components(config, kind)
        for name, state_idx, r_base_cat in components:
            per_component[(sensor_id, name)] = {
                'stamp': [], 'z': [], 'residual': [], 'nu': [],
                'raw_cov': [], 'gt_vyaw': [],
                'state_idx': state_idx, 'r_base_cat': r_base_cat,
            }

        for stamp, msg in resolved_sensor_msgs[s['topic']]:
            x_true = gt_track.interpolate(stamp)
            if x_true is None:
                continue  # outside ground-truth time range
            if kind == 'odom':
                res = rh.measurement_from_odom(
                    msg, config, covs['pose'], covs['twist'])
            else:
                res = rh.measurement_from_imu(
                    msg, config, covs['orient'], covs['avel'], covs['accel'])
            if res is None:
                continue
            z, H, R = res
            record = records_by_sensor_stamp.get(sensor_id, {}).get(stamp)

            for j, (name, state_idx, r_base_cat) in enumerate(components):
                entry = per_component[(sensor_id, name)]
                entry['stamp'].append(stamp)
                entry['z'].append(float(z[j]))
                entry['residual'].append(lc.residual(z[j], H[j], x_true))
                entry['nu'].append(float(record.nu[j]) if record is not None else float('nan'))
                entry['raw_cov'].append(_raw_covariance_diag(msg, kind, state_idx))
                # Ground-truth yaw rate at this residual's own timestamp — the
                # conditioning variable for a motion-dependent R_base
                # (r_base_model.py). Must be ground truth, not the measured
                # rate: a yaw-rate fault would otherwise inflate its own
                # denominator and partly cancel itself out of the label.
                entry['gt_vyaw'].append(float(x_true[VYAW]))

    for key in per_component:
        entry = per_component[key]
        for field in ('stamp', 'z', 'residual', 'nu', 'raw_cov', 'gt_vyaw'):
            entry[field] = np.asarray(entry[field], dtype=float)

    # Common 50 Hz timeline spanning every stream that has data.
    all_stamps = np.concatenate(
        [per_component[k]['stamp'] for k in per_component if per_component[k]['stamp'].size])
    if all_stamps.size == 0:
        raise RuntimeError("no sensor measurements landed inside the ground-truth time range")
    t0, t_end = float(all_stamps.min()), float(all_stamps.max())
    ticks = build_timeline(t0, t_end, rate_hz)

    fault_cols = {}
    if raw.get(FAULT_STATE_TOPIC):
        parsed = fault_state_mod.parse_fault_state_messages(raw[FAULT_STATE_TOPIC])
        f_stamps = parsed['stamps']
        f_idx = zoh_index(f_stamps, ticks)
        for col, values in parsed.items():
            if col == 'stamps':
                continue
            held = np.array(
                [values[i] if i >= 0 else None for i in f_idx], dtype=object)
            fault_cols[col] = held

    rows = []
    for s in sensors:
        sensor_id = s['sensor_id']
        sensor_name = _SENSOR_NAME[sensor_id]
        components = enumerate_components(s['config'], s['kind'])
        nominal_period = _NOMINAL_PERIOD[sensor_id]

        comp_resampled = {}
        for name, state_idx, r_base_cat in components:
            entry = per_component[(sensor_id, name)]
            held_z, dt_since_last, idx = zoh_resample(entry['stamp'], entry['z'], ticks)
            held_nu, _, _ = zoh_resample(entry['stamp'], entry['nu'], ticks)
            held_res, _, _ = zoh_resample(entry['stamp'], entry['residual'], ticks)
            held_cov, _, _ = zoh_resample(entry['stamp'], entry['raw_cov'], ticks)
            comp_resampled[name] = dict(
                held_z=held_z, dt=dt_since_last, idx=idx, held_nu=held_nu,
                held_res=held_res, held_cov=held_cov,
                r_base=covs[r_base_cat], raw_stamp=entry['stamp'],
                raw_residual=entry['residual'], raw_gt_vyaw=entry['gt_vyaw'],
                featurizer=SlidingWindowFeaturizer(
                    f'{sensor_name}_{name}', nominal_period, window=window),
            )

        for k in range(window - 1, len(ticks), stride_ticks):
            row = {'tick': k, 'stamp': float(ticks[k]), 'sensor_id': sensor_id}
            t_lo = float(ticks[k - window + 1])
            t_hi = float(ticks[k])

            sensor_has_data = False
            norm_sq_errors = []  # residual^2 / r_base, pooled across this sensor's components
            for name, state_idx, r_base_cat in components:
                cr = comp_resampled[name]
                feats = cr['featurizer'].features_at(
                    k, cr['held_z'], cr['dt'], cr['idx'],
                    held_nu=cr['held_nu'] if include_filter_internals else None)
                if feats is None:
                    continue
                sensor_has_data = True
                row.update(feats)
                row[f'excluded_raw_cov_{sensor_name}_{name}'] = float(cr['held_cov'][k])

                lo_i = np.searchsorted(cr['raw_stamp'], t_lo, side='left')
                hi_i = np.searchsorted(cr['raw_stamp'], t_hi, side='right')
                window_residuals = cr['raw_residual'][lo_i:hi_i]

                # Motion-conditioned R_base (r_base_model.py). Evaluated over
                # the SAME window as the residual MSE it normalizes, so the
                # ratio compares like with like; a constant here encodes yaw
                # rate rather than sensor health (MVP_EXECUTION_PLAN.md §5.1).
                window_gt_vyaw = cr['raw_gt_vyaw'][lo_i:hi_i]
                omega_sq = (float(np.mean(window_gt_vyaw ** 2))
                            if window_gt_vyaw.size else float('nan'))
                component_key = f'{sensor_name}_{name}'
                if r_base_model is not None and np.isfinite(omega_sq):
                    r_base_win = r_base_model.evaluate(component_key, omega_sq)
                else:
                    r_base_win = cr['r_base']
                row[f'diag_gt_yawrate_sq_{component_key}'] = omega_sq
                row[f'diag_r_base_{component_key}'] = r_base_win

                inst_res = cr['held_res'][k]
                row[f'label_R_inst_{sensor_name}_{name}'] = (
                    lc.instantaneous_label(inst_res) if np.isfinite(inst_res) else float('nan'))

                mse, missing = lc.windowed_mse_label(window_residuals)
                row[f'label_R_win_{sensor_name}_{name}'] = mse
                var_diag, _ = lc.windowed_variance_diagnostic(window_residuals)
                row[f'diag_var_{sensor_name}_{name}'] = var_diag
                row[f'w_label_{sensor_name}_{name}'] = lc.reliability_weight_from_label(
                    mse, r_base_win)

                if not missing:
                    norm_sq_errors.extend((window_residuals ** 2) / r_base_win)

            if not sensor_has_data:
                continue

            # Combined per-sensor label (§7A.2: "one shared model ... per
            # sensor" — a single log(R) target per sensor, not per
            # component). Each component's squared residual is normalized by
            # its own R_base before pooling, so components with different
            # physical units (e.g. GPS metres^2 vs IMU rad^2) combine
            # sensibly into one dimensionless "how wrong is this sensor"
            # scalar; reliability_weight_from_label(..., R_base=1.0) then
            # just inverts that dimensionless scalar.
            if norm_sq_errors:
                combined_mse = float(np.mean(norm_sq_errors))
                row[f'label_R_win_{sensor_name}'] = combined_mse
                row[f'w_label_{sensor_name}'] = lc.reliability_weight_from_label(
                    combined_mse, R_base=1.0)
                # Decision 1 (RELIABILITY_MODEL_DESIGN.md §7): the actual
                # MLP/GRU training target, ratio floored at 1.0 before the
                # log so a parked/stationary sensor can't score as "better
                # than nominal" — see label_computation.log_reliability_target.
                row[f'log_label_R_win_{sensor_name}'] = lc.log_reliability_target(
                    combined_mse)
            else:
                row[f'label_R_win_{sensor_name}'] = float('nan')
                row[f'w_label_{sensor_name}'] = 1.0
                row[f'log_label_R_win_{sensor_name}'] = float('nan')

            for col, held in fault_cols.items():
                row[col] = held[k]

            rows.append(row)

    # Cross-sensor consistency features (§2.4/§2.7 — the highest-value
    # signal, computed once per output row from whichever streams exist).
    _add_cross_sensor_features(rows, per_component, ticks, window, covs)

    df = pd.DataFrame(rows)
    write_run_csv(df, out_path,
                   run_config={
                       'include_filter_internals': include_filter_internals,
                       # Which denominator the labels were computed against.
                       # Mixing conditioned and constant-R_base runs in one
                       # dataset would silently combine two different targets,
                       # so the assembler (T7) must assert on this.
                       'r_base_model': (r_base_model.to_dict()['kind']
                                        if r_base_model is not None
                                        else 'constant'),
                   })
    return df


def _add_cross_sensor_features(rows, per_component, ticks, window, covs):
    """Adds odom-vs-IMU yaw-rate consistency to every row (cheap, always
    available whenever both odom0/vyaw and imu0/vyaw exist). The
    accel-vs-odom and odom-vs-GPS consistency checks are documented as
    follow-up work in the plan's out-of-scope list for this pass — wiring
    them in requires the same windowed-integral machinery and is left for
    the dataset-assembler stage once real bags exist to validate against."""
    wheel_vyaw = per_component.get(('odom0', 'vyaw'))
    imu_vyaw = per_component.get(('imu0', 'vyaw'))
    if wheel_vyaw is None or imu_vyaw is None:
        return
    held_w, _, _ = zoh_resample(wheel_vyaw['stamp'], wheel_vyaw['z'], ticks)
    held_i, _, _ = zoh_resample(imu_vyaw['stamp'], imu_vyaw['z'], ticks)
    diff = held_w - held_i
    for row in rows:
        k = row['tick']
        lo = k - window + 1
        d_win = diff[lo:k + 1]
        if np.all(np.isnan(d_win)):
            continue
        row['xcheck_odom_yawrate_minus_gyro_z_mean'] = float(np.nanmean(d_win))
        row['xcheck_odom_yawrate_minus_gyro_z_var'] = float(np.nanvar(d_win))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bag', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--ekf-config', required=True)
    p.add_argument('--robot-name', default='husky')
    p.add_argument('--window-sec', type=float, default=4.0)
    p.add_argument('--stride-ticks', type=int, default=STRIDE)
    p.add_argument('--rate-hz', type=float, default=RATE_HZ)
    p.add_argument('--include-filter-internals',
                    action=argparse.BooleanOptionalAction, default=True,
                    help="Include EKF innovation features (nu_mean/nu_var). "
                         "Design doc Decision 2: pass "
                         "--no-include-filter-internals to export the "
                         "signal-only variant kept for the clean novelty "
                         "claim (RELIABILITY_MODEL_DESIGN.md §7).")
    p.add_argument('--r-base-model', default=None,
                    help="JSON from `calibrate_r_base --model-out`: a "
                         "motion-conditioned, per-component R_base. Without "
                         "it labels use the per-category constants, which "
                         "encode yaw rate rather than sensor health "
                         "(MVP_EXECUTION_PLAN.md 5.1).")
    args = p.parse_args()

    model = (RBaseModel.load(args.r_base_model)
             if args.r_base_model else None)
    df = run_export(args.bag, args.out, args.ekf_config, args.robot_name,
                     args.window_sec, args.stride_ticks, args.rate_hz,
                     args.include_filter_internals, model)
    print(f'wrote {len(df)} rows to {args.out} ({args.out}.manifest.json)')


if __name__ == '__main__':
    main()
