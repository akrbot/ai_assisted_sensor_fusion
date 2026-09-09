"""Offline, in-process replay of EkfCore against bagged raw sensor messages.

Mirrors EkfNodeBase's live behavior (predict-on-timer + update-per-message)
without any ROS node or publishing, so the exporter can read
`ekf.last_update` (innovation/S/NIS, kalmanfilters/ekf_core.py) directly for
the EKF-internals input features.

Correctness note: this replay's predict cadence (predict once per incoming
message, not on a fixed 50 Hz timer) will differ numerically in tiny ways
from a live run. That is acceptable because LABELS NEVER DEPEND ON THIS —
labels come from ground truth + raw `z` only (label_computation.py). This
replay only supplies the optional innovation/NIS/S *features*, so a small
discrepancy here can perturb a feature, never corrupt a label.
"""

import yaml

from kalmanfilters.ekf_core import EkfCore
from kalmanfilters import ros_helpers as rh

# Fallback covariance defaults, matching EkfNodeBase's declared defaults
# (kalmanfilters/kalmanfilters/ekf_node_base.py) for yaml files that omit them.
_DEFAULT_POSE_COV = 1e-3
_DEFAULT_TWIST_COV = 1e-3
_DEFAULT_ORIENT_COV = 1e-3
_DEFAULT_AVEL_COV = 1e-3
_DEFAULT_ACCEL_COV = 1e-2


def load_ekf_params(ekf_yaml_path: str) -> dict:
    with open(ekf_yaml_path) as f:
        doc = yaml.safe_load(f)
    # Repo convention: top-level key is the '/**' wildcard (see
    # kalmanfilters/config/ekf_local.yaml / ekf_global.yaml).
    return doc['/**']['ros__parameters']


def default_covariances(params: dict) -> dict:
    """The five default_*_cov fallbacks, from the yaml if present else the
    same hardcoded defaults EkfNodeBase declares."""
    return {
        'pose': float(params.get('default_pose_cov', _DEFAULT_POSE_COV)),
        'twist': float(params.get('default_twist_cov', _DEFAULT_TWIST_COV)),
        'orient': float(params.get('default_orient_cov', _DEFAULT_ORIENT_COV)),
        'avel': float(params.get('default_avel_cov', _DEFAULT_AVEL_COV)),
        'accel': float(params.get('default_accel_cov', _DEFAULT_ACCEL_COV)),
    }


def replay_ekf(sensor_msgs_by_topic: dict, ekf_yaml_path: str,
                topic_config: dict) -> list:
    """Replay one EkfCore instance against merged, time-sorted sensor msgs.

    Parameters
    ----------
    sensor_msgs_by_topic : {topic: [(stamp_sec, msg), ...]}
        Output of bag_reader.read_all_messages for the raw sensor topics.
    ekf_yaml_path : str
        Path to ekf_local.yaml or ekf_global.yaml — supplies Q, P0,
        two_d_mode, mahalanobis_threshold, and the sensor *_config arrays.
    topic_config : {topic: {'sensor_id': str, 'kind': 'odom' | 'imu'}}
        Maps each raw sensor topic to the sensor_id used in the yaml's
        `*_config` params (e.g. 'odom0', 'imu0', 'odom1') and its message
        kind, so the correct ros_helpers parser is used.

    Returns
    -------
    list[EkfUpdateRecord] — one per applied *or* gated update, in time order.
    """
    params = load_ekf_params(ekf_yaml_path)

    ekf = EkfCore(
        params['process_noise_covariance'],
        params['initial_estimate_covariance'],
        two_d_mode=bool(params.get('two_d_mode', True)),
    )
    thresh = float(params.get('mahalanobis_threshold', 0.0))
    mahalanobis_threshold = thresh if thresh > 0.0 else None

    covs = default_covariances(params)
    default_pose_cov = covs['pose']
    default_twist_cov = covs['twist']
    default_orient_cov = covs['orient']
    default_avel_cov = covs['avel']
    default_accel_cov = covs['accel']

    sensor_configs = {}
    for topic, info in topic_config.items():
        sensor_id = info['sensor_id']
        cfg_key = f'{sensor_id}_config'
        if cfg_key in params:
            sensor_configs[sensor_id] = list(params[cfg_key])

    # Merge all configured topics into one time-sorted (stamp, topic, msg) stream.
    stream = []
    for topic, msgs in sensor_msgs_by_topic.items():
        if topic not in topic_config:
            continue
        for stamp, msg in msgs:
            stream.append((stamp, topic, msg))
    stream.sort(key=lambda item: item[0])

    records = []
    last_stamp = None
    for stamp, topic, msg in stream:
        if last_stamp is not None:
            dt = stamp - last_stamp
            if dt > 0.0:
                ekf.predict(dt)
        last_stamp = stamp

        info = topic_config[topic]
        sensor_id, kind = info['sensor_id'], info['kind']
        cfg = sensor_configs.get(sensor_id)
        if cfg is None:
            continue

        if kind == 'odom':
            res = rh.measurement_from_odom(
                msg, cfg, default_pose_cov, default_twist_cov)
        else:
            res = rh.measurement_from_imu(
                msg, cfg, default_orient_cov, default_avel_cov, default_accel_cov)
        if res is None:
            continue
        z, H, R = res

        # Mirrors the exact hardcoded seeding rules in
        # ekf_local_node.py/ekf_global_node.py's configure_sensors(): IMU
        # always seeds on the first message, GPS ('odom1') seeds via an
        # explicit seed_on_first=True call, wheel odom ('odom0') never seeds.
        # If those call sites change, update this mapping to match.
        seeds_on_first = (kind == 'imu') or (sensor_id == 'odom1')

        if not ekf.initialized:
            if seeds_on_first:
                ekf.seed(z, H)
            continue

        ekf.update(z, H, R, mahalanobis_threshold, sensor_id=sensor_id, stamp=stamp)
        if ekf.last_update is not None:
            records.append(ekf.last_update)

    return records
