"""Pure-math sanity tests for EkfCore (no ROS required)."""

import numpy as np

from kalmanfilters.ekf_core import EkfCore, STATE_DIM, X, Y, YAW, VX, VYAW


def _make_filter():
    q = (np.eye(STATE_DIM) * 0.01).flatten()
    p0 = (np.eye(STATE_DIM) * 1.0).flatten()
    return EkfCore(q, p0, two_d_mode=True)


def test_predict_moves_forward():
    """With vx>0 and yaw=0 the robot should advance in +x."""
    ekf = _make_filter()
    ekf.x[VX] = 1.0
    ekf.initialized = True
    ekf.predict(1.0)
    assert ekf.x[X] > 0.9
    assert abs(ekf.x[Y]) < 1e-6


def test_position_update_pulls_state():
    """A position measurement should move the estimate toward it."""
    ekf = _make_filter()
    ekf.initialized = True
    H = np.zeros((2, STATE_DIM))
    H[0, X] = 1.0
    H[1, Y] = 1.0
    R = np.eye(2) * 0.1
    ekf.update(np.array([5.0, 0.0]), H, R)
    assert ekf.x[X] > 0.0
    assert ekf.x[X] < 5.0  # not all the way (measurement noise)


def test_convergence_repeated_updates():
    """Repeated consistent position fixes should converge near the truth."""
    ekf = _make_filter()
    ekf.initialized = True
    H = np.zeros((2, STATE_DIM))
    H[0, X], H[1, Y] = 1.0, 1.0
    R = np.eye(2) * 0.1
    for _ in range(50):
        ekf.predict(0.02)
        ekf.update(np.array([3.0, 2.0]), H, R)
    assert abs(ekf.x[X] - 3.0) < 0.2
    assert abs(ekf.x[Y] - 2.0) < 0.2


def test_mahalanobis_gate_rejects_outlier():
    """A wild measurement should be gated out when threshold is tight."""
    ekf = _make_filter()
    ekf.P = np.eye(STATE_DIM) * 0.01
    ekf.initialized = True
    H = np.zeros((1, STATE_DIM))
    H[0, X] = 1.0
    R = np.eye(1) * 0.01
    applied = ekf.update(np.array([100.0]), H, R, mahalanobis_threshold=3.0)
    assert applied is False


def test_yaw_wraps():
    ekf = _make_filter()
    ekf.x[YAW] = 3.1
    ekf.x[VYAW] = 1.0
    ekf.initialized = True
    ekf.predict(1.0)
    assert -np.pi < ekf.x[YAW] <= np.pi


def test_last_update_exposes_hand_computed_nu_S_nis():
    """last_update should carry innovation/S/NIS matching a hand computation,
    tagged with the caller-supplied sensor_id/stamp."""
    ekf = _make_filter()
    ekf.initialized = True
    ekf.x[X] = 2.0
    ekf.P = np.eye(STATE_DIM) * 0.5
    H = np.zeros((1, STATE_DIM))
    H[0, X] = 1.0
    R = np.array([[0.25]])
    applied = ekf.update(np.array([5.0]), H, R,
                         sensor_id='test_sensor', stamp=1.23)
    # nu = 5 - 2 = 3; S = P[X,X] + R = 0.5 + 0.25 = 0.75; nis = 3^2/0.75 = 12.0
    assert applied is True
    rec = ekf.last_update
    assert rec.sensor_id == 'test_sensor'
    assert rec.stamp == 1.23
    assert rec.applied is True
    np.testing.assert_allclose(rec.nu, [3.0])
    np.testing.assert_allclose(rec.S, [[0.75]])
    assert abs(rec.nis - 12.0) < 1e-9
    np.testing.assert_allclose(rec.z, [5.0])


def test_nis_always_computed_without_threshold():
    """Regression: NIS must populate even when gating is off — the repo's
    default mahalanobis_threshold (0.0 -> None) leaves gating disabled, so
    features would otherwise never be available."""
    ekf = _make_filter()
    ekf.initialized = True
    H = np.zeros((1, STATE_DIM))
    H[0, X] = 1.0
    ekf.update(np.array([1.0]), H, np.array([[0.1]]))
    assert ekf.last_update is not None
    assert ekf.last_update.nis is not None
    assert ekf.last_update.applied is True
