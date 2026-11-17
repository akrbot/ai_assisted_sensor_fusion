"""Replay the custom EKF over one bag, fixed-R vs AI-assisted, local + global.

Runs in the ROS python (needs kalmanfilters, rosbag2_py):

    source install/setup.bash
    python3 aiasf_eval/replay_custom.py --bag ~/bags_eval/<run> \
        --weights ~/eval_loc/weights/<run>.csv --out ~/eval_loc/traj/<run>__custom.csv

Mirrors aiasf_dataset.ekf_replay.replay_ekf (predict per incoming message,
update per message, same seeding rules, same yaml), with one change for the
AI-assisted variants: each measurement's R is replaced by
    R_eff = R / w_s(t)
where w_s(t) is the latest model weight for that sensor with stamp <= t
(zero-order hold, causal). Before the first window is full (4 s), w = 1.
GPS (odom1) is never re-weighted: the model has wheel + IMU heads only.

Output: one row per ground-truth sample (30 Hz) with gt_x, gt_y, gt_yaw and
<filter>_{x,y,yaw} for filters cl_fixed, cl_ai (local) and cg_fixed, cg_ai
(global). Estimates are the latest posterior at or before the GT stamp.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from aiasf_dataset import bag_reader
from aiasf_dataset.ekf_replay import default_covariances, load_ekf_params
from aiasf_dataset.truth_interpolation import GroundTruthTrack
from kalmanfilters import ros_helpers as rh
from kalmanfilters.ekf_core import EkfCore
from ament_index_python.packages import get_package_share_directory

GT_TOPIC = '/gazebo/model_states'
SENSOR_HEAD = {'odom0': 'wheel', 'imu0': 'imu'}


STATE_NAME = {6: 'vx', 5: 'yaw', 11: 'vyaw'}
SENSOR_PREFIX = {'odom0': 'wheel', 'imu0': 'imu'}
# Numerical floor for calibrated R_base (std 1e-4). The fitted intercepts go
# down to 1e-14 (imu_yaw: orientation is near-exact in sim); a floor keeps the
# innovation covariance well-conditioned without changing which sensor wins.
R_FLOOR = 1e-8
OMEGA_WINDOW = 4.0      # s — same window the R_base calibration used


def run_filter(stream, params, weights=None, rbase=None, mapping='linear',
               tau=0.2, protected=()):
    """stream: time-sorted [(stamp, sensor_id, kind, msg)]. Returns arrays
    (t, x, y, yaw) of the posterior after every processed message.

    rbase None -> R from the message covariance (as configured, = what
    robot_localization uses). rbase = coefficients dict -> wheel/IMU diagonal
    R_i = a_i + b_i * mean(omega^2) over the last 4 s, omega being the
    filter's OWN fused yaw-rate estimate (r_base_model.py's inference rule).
    weights (only meaningful with rbase): R_eff = R / w (inference.py)."""
    ekf = EkfCore(params['process_noise_covariance'],
                  params['initial_estimate_covariance'],
                  two_d_mode=bool(params.get('two_d_mode', True)))
    om_t, om_sq = [], []          # history of the filter's own yaw rate
    om_mean = 0.0
    om_next = 0.0
    th = float(params.get('mahalanobis_threshold', 0.0))
    th = th if th > 0.0 else None
    cov = default_covariances(params)
    cfgs = {sid: list(params[f'{sid}_config'])
            for sid in ('odom0', 'imu0', 'odom1') if f'{sid}_config' in params}

    if weights is not None:
        w_t = weights['stamp'].to_numpy()
        w_cols = {sid: weights[f'w_{h}'].to_numpy() for sid, h in SENSOR_HEAD.items()}

    out_t, out_x, out_y, out_yaw = [], [], [], []
    last = None
    for stamp, sid, kind, msg in stream:
        cfg = cfgs.get(sid)
        if cfg is None:
            continue
        if last is not None and stamp - last > 0.0:
            ekf.predict(stamp - last)
        last = stamp
        if kind == 'odom':
            res = rh.measurement_from_odom(msg, cfg, cov['pose'], cov['twist'])
        else:
            res = rh.measurement_from_imu(msg, cfg, cov['orient'], cov['avel'], cov['accel'])
        if res is None:
            continue
        z, H, R = res
        if not ekf.initialized:
            if kind == 'imu' or sid == 'odom1':
                ekf.seed(z, H)
            continue
        if rbase is not None and sid in SENSOR_PREFIX:
            if stamp >= om_next:          # refresh mean(omega^2) every 0.2 s
                lo = np.searchsorted(om_t, stamp - OMEGA_WINDOW)
                om_mean = float(np.mean(om_sq[lo:])) if len(om_sq) > lo else 0.0
                om_next = stamp + 0.2
            R = np.array(R, dtype=float)
            for row in range(H.shape[0]):
                comp = f'{SENSOR_PREFIX[sid]}_{STATE_NAME[int(np.argmax(np.abs(H[row])))]}'
                c = rbase[comp]
                R[row, :] = 0.0
                R[:, row] = 0.0
                R[row, row] = max(c['a'] + c['b'] * om_mean, R_FLOOR)
        if weights is not None and sid in w_cols:
            i = int(np.searchsorted(w_t, stamp, side='right')) - 1
            w = float(w_cols[sid][i]) if i >= 0 else 1.0
            if mapping == 'linear':
                R = np.asarray(R, dtype=float) / w
            elif w < tau:
                # gating mapping (inference.py docstring / PROJECT_PLAN 4.3):
                # reject the flagged sensor's measurement rows, EXCEPT rows
                # for a state no other fused sensor observes (`protected`):
                # rejecting a sole source can only make the estimate worse.
                keep = [r for r in range(H.shape[0])
                        if (sid, int(np.argmax(np.abs(H[r])))) in protected]
                if not keep:
                    continue
                z, H = np.asarray(z)[keep], np.asarray(H)[keep]
                R = np.asarray(R, dtype=float)[np.ix_(keep, keep)]
        ekf.update(z, H, R, th, sensor_id=sid, stamp=stamp)
        om_t.append(stamp)
        om_sq.append(float(ekf.x[11]) ** 2)
        out_t.append(stamp)
        out_x.append(ekf.x[0])
        out_y.append(ekf.x[1])
        out_yaw.append(ekf.x[5])
    return (np.array(out_t), np.array(out_x), np.array(out_y), np.array(out_yaw))


def hold(t_src, v_src, t_q):
    i = np.searchsorted(t_src, t_q, side='right') - 1
    out = np.full(len(t_q), np.nan)
    ok = i >= 0
    out[ok] = v_src[i[ok]]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bag', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--robot-name', default='husky')
    p.add_argument('--rbase', default=os.path.expanduser(
        '~/datasets/r_base_model__ekf_local.json'))
    p.add_argument('--heading', choices=('abs', 'rate'), default='abs',
                   help="abs: as configured (IMU absolute yaw fused). rate: "
                        "IMU yaw NOT fused, heading from wheel + gyro yaw RATES "
                        "only (no absolute heading reference)")
    p.add_argument('--tau', type=float, default=0.2,
                   help='gating threshold on w (w < tau -> reject)')
    a = p.parse_args()

    share = get_package_share_directory('kalmanfilters')
    cfg_local = load_ekf_params(os.path.join(share, 'config', 'ekf_local.yaml'))
    cfg_global = load_ekf_params(os.path.join(share, 'config', 'ekf_global.yaml'))
    if a.heading == 'rate':
        for cfg in (cfg_local, cfg_global):
            imu_cfg = list(cfg['imu0_config'])
            imu_cfg[5] = False          # yaw
            cfg['imu0_config'] = imu_cfg

    topics = {cfg_global['odom0']: ('odom0', 'odom'),
              cfg_global['imu0']: ('imu0', 'imu'),
              cfg_global['odom1']: ('odom1', 'odom')}
    raw = bag_reader.read_all_messages(a.bag, [GT_TOPIC] + list(topics))
    stream = []
    for topic, (sid, kind) in topics.items():
        for stamp, msg in bag_reader.with_header_stamps(raw[topic]):
            stream.append((stamp, sid, kind, msg))
    stream.sort(key=lambda r: r[0])
    local_stream = [r for r in stream if r[1] != 'odom1']

    weights = pd.read_csv(a.weights)
    gt = GroundTruthTrack(raw[GT_TOPIC], robot_name=a.robot_name)

    df = pd.DataFrame({'t': gt.t, 'gt_x': gt.pos[:, 0], 'gt_y': gt.pos[:, 1],
                       'gt_yaw': gt.rpy[:, 2]})
    rb = json.load(open(a.rbase))['coefficients']
    # fixed   : message-covariance R, as configured (= robot_localization's R)
    # ailin   : R / w           (linear-inverse mapping, inference.py default)
    # aigate  : reject when w < tau (gating mapping), sole sources protected
    # rbase*  : calibrated motion-conditioned R_base instead of message R
    # Sole-source protection: a state that no OTHER fused sensor observes is
    # never gated. Wheel vx is the only velocity measurement in the local
    # filter (GPS observes position in the global one); IMU yaw, when fused
    # (--heading abs), is the only absolute heading in both filters.
    prot_local = {('odom0', 6), ('imu0', 5)}
    prot_global = {('imu0', 5)}
    runs = {'cl_fixed': (local_stream, cfg_local, None, None, 'linear', ()),
            'cl_ailin': (local_stream, cfg_local, weights, None, 'linear', ()),
            'cl_aigate': (local_stream, cfg_local, weights, None, 'gate', prot_local),
            'cl_rbaseai': (local_stream, cfg_local, weights, rb, 'linear', ()),
            'cg_fixed': (stream, cfg_global, None, None, 'linear', ()),
            'cg_ailin': (stream, cfg_global, weights, None, 'linear', ()),
            'cg_aigate': (stream, cfg_global, weights, None, 'gate', prot_global),
            'cg_rbaseai': (stream, cfg_global, weights, rb, 'linear', ())}
    for name, (st, cfg, w, r, mp, prot) in runs.items():
        t, x, y, yaw = run_filter(st, cfg, w, r, mapping=mp, tau=a.tau,
                                  protected=prot)
        df[f'{name}_x'] = hold(t, x, df['t'].to_numpy())
        df[f'{name}_y'] = hold(t, y, df['t'].to_numpy())
        df[f'{name}_yaw'] = hold(t, yaw, df['t'].to_numpy())
    # weight trace on the same grid, for plotting
    for h in ('wheel', 'imu'):
        df[f'w_{h}'] = hold(weights['stamp'].to_numpy(),
                            weights[f'w_{h}'].to_numpy(), df['t'].to_numpy())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f'{os.path.basename(a.bag)}: {len(df)} GT rows -> {a.out}')


if __name__ == '__main__':
    main()
