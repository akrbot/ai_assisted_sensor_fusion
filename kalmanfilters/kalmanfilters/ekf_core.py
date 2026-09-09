#!/usr/bin/env python3
"""
Transparent 15-state Extended Kalman Filter — pure math, no ROS.

State vector (matches robot_localization's convention so outputs are directly
comparable to the stock EKF):

    index:  0  1  2   3     4      5    6   7   8    9      10      11     12  13  14
    state: [x, y, z, roll, pitch, yaw, vx, vy, vz, vroll, vpitch, vyaw, ax, ay, az]

Angles (indices 3,4,5) are in radians and kept wrapped to (-pi, pi].

The motion model is a constant-acceleration kinematic model expressed in the
WORLD frame. Body-frame velocities are rotated into the world frame using the
current orientation; this rotation is what makes the filter "extended" (the
state-transition Jacobian F depends on the state). For a planar diff-drive the
model is very nearly linear, but we keep the full Jacobian for correctness and
so the same core serves the global filter.

This class deliberately knows nothing about ROS messages. Nodes are responsible
for converting sensor messages into (z, H, R) triples and calling update().
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

STATE_DIM = 15

# Convenient named indices.
X, Y, Z = 0, 1, 2
ROLL, PITCH, YAW = 3, 4, 5
VX, VY, VZ = 6, 7, 8
VROLL, VPITCH, VYAW = 9, 10, 11
AX, AY, AZ = 12, 13, 14


def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class EkfUpdateRecord:
    """Snapshot of the most recent update() call, for feature extraction /
    debugging. EkfCore stays ROS-free; sensor_id is an opaque string supplied
    by the caller (e.g. 'odom0', 'imu0', 'odom1')."""
    sensor_id: Optional[str]
    stamp: Optional[float]
    z: np.ndarray
    H: np.ndarray
    nu: np.ndarray      # innovation, post angle-wrap
    S: np.ndarray
    nis: float
    applied: bool


class EkfCore:
    """A 15-state EKF with a kinematic motion model.

    Parameters
    ----------
    process_noise_covariance : (15, 15) array
        Continuous-time process noise Q. Scaled by dt in predict().
    initial_estimate_covariance : (15, 15) array
        Initial state covariance P0.
    two_d_mode : bool
        If True, the out-of-plane states (z, roll, pitch, vz, vroll, vpitch,
        ax? ) are held at zero with tiny covariance so the filter stays planar.
    """

    def __init__(self, process_noise_covariance, initial_estimate_covariance,
                 two_d_mode=True):
        self.Q = np.asarray(process_noise_covariance, dtype=float).reshape(
            STATE_DIM, STATE_DIM)
        self.P = np.asarray(initial_estimate_covariance, dtype=float).reshape(
            STATE_DIM, STATE_DIM).copy()
        self.x = np.zeros(STATE_DIM)
        self.two_d_mode = two_d_mode
        self.initialized = False
        self.last_update: Optional[EkfUpdateRecord] = None

        # States forced to zero when running in 2D mode.
        self._planar_zero = [Z, ROLL, PITCH, VZ, VROLL, VPITCH, AZ]

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict(self, dt: float) -> None:
        """Advance the state and covariance forward by dt seconds."""
        if dt <= 0.0:
            return

        F = self._transition_jacobian(dt)
        self.x = self._motion_model(self.x, dt)
        self.x[ROLL] = wrap_angle(self.x[ROLL])
        self.x[PITCH] = wrap_angle(self.x[PITCH])
        self.x[YAW] = wrap_angle(self.x[YAW])

        # P = F P F^T + Q*dt   (continuous Q discretized by dt)
        self.P = F @ self.P @ F.T + self.Q * dt
        self._enforce_symmetry()
        if self.two_d_mode:
            self._apply_2d_constraint()

    def _motion_model(self, x, dt):
        """Constant-acceleration kinematics; body vel rotated to world frame."""
        roll, pitch, yaw = x[ROLL], x[PITCH], x[YAW]
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        # Rotation body->world (ZYX). For 2D this collapses to planar yaw.
        R = np.array([
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp,     cp * sr,                cp * cr],
        ])
        vel_body = x[VX:VZ + 1]
        acc_body = x[AX:AZ + 1]
        vel_world = R @ vel_body
        acc_world = R @ acc_body

        xn = x.copy()
        xn[X:Z + 1] += vel_world * dt + 0.5 * acc_world * dt * dt
        xn[ROLL:YAW + 1] += x[VROLL:VYAW + 1] * dt
        xn[VX:VZ + 1] += acc_body * dt
        return xn

    def _transition_jacobian(self, dt):
        """Numerical Jacobian of the motion model about the current state.

        A numerical Jacobian keeps the code readable and is plenty accurate at
        50 Hz; swap for an analytic one later if profiling demands it.
        """
        eps = 1e-6
        F = np.eye(STATE_DIM)
        f0 = self._motion_model(self.x, dt)
        for j in range(STATE_DIM):
            dx = np.zeros(STATE_DIM)
            dx[j] = eps
            fj = self._motion_model(self.x + dx, dt)
            F[:, j] = (fj - f0) / eps
        return F

    # ------------------------------------------------------------------ #
    # Correction
    # ------------------------------------------------------------------ #
    def update(self, z, H, R, mahalanobis_threshold=None,
               sensor_id=None, stamp=None) -> bool:
        """Fuse a measurement.

        Parameters
        ----------
        z : (m,) array       measurement
        H : (m, 15) array    measurement matrix (selects/maps measured states)
        R : (m, m) array     measurement noise covariance
        mahalanobis_threshold : float or None
            If set, reject the measurement when the normalized innovation
            squared (NIS) exceeds threshold**2 (chi-square outlier gate).
        sensor_id : str or None
            Opaque caller-supplied identifier, stashed on `self.last_update`
            for feature extraction / debugging. Not used by the filter math.
        stamp : float or None
            Caller-supplied timestamp (seconds), stashed the same way.

        Returns
        -------
        bool : True if the measurement was applied, False if gated out.
        """
        z = np.asarray(z, dtype=float).ravel()
        H = np.asarray(H, dtype=float).reshape(z.shape[0], STATE_DIM)
        R = np.asarray(R, dtype=float).reshape(z.shape[0], z.shape[0])

        if not self.initialized:
            return False

        innovation = z - H @ self.x
        # Wrap any angular components of the innovation.
        for i in range(z.shape[0]):
            row = H[i]
            ang_idx = [k for k in (ROLL, PITCH, YAW) if abs(row[k]) > 0.5]
            if ang_idx:
                innovation[i] = wrap_angle(innovation[i])

        S = H @ self.P @ H.T + R

        # NIS is always computed (not just when gating is enabled) so it is
        # available as a feature even with the repo's default
        # mahalanobis_threshold: 0.0 (disabled).
        nis = float(innovation @ np.linalg.solve(S, innovation))
        gated = mahalanobis_threshold is not None and nis > mahalanobis_threshold ** 2

        self.last_update = EkfUpdateRecord(
            sensor_id=sensor_id, stamp=stamp, z=z.copy(), H=H.copy(),
            nu=innovation.copy(), S=S.copy(), nis=nis, applied=not gated)

        if gated:
            return False

        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.x[ROLL] = wrap_angle(self.x[ROLL])
        self.x[PITCH] = wrap_angle(self.x[PITCH])
        self.x[YAW] = wrap_angle(self.x[YAW])

        # Joseph form for numerical stability of P.
        I_KH = np.eye(STATE_DIM) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self._enforce_symmetry()
        if self.two_d_mode:
            self._apply_2d_constraint()
        return True

    def seed(self, z, H) -> None:
        """Initialize state from the first absolute measurement."""
        H = np.asarray(H, dtype=float)
        z = np.asarray(z, dtype=float).ravel()
        for i in range(z.shape[0]):
            idx = int(np.argmax(np.abs(H[i])))
            if abs(H[i, idx]) > 0.5:
                self.x[idx] = z[i]
        self.initialized = True

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _enforce_symmetry(self):
        self.P = 0.5 * (self.P + self.P.T)

    def _apply_2d_constraint(self):
        for i in self._planar_zero:
            self.x[i] = 0.0
            self.P[i, :] = 0.0
            self.P[:, i] = 0.0
            self.P[i, i] = 1e-6
