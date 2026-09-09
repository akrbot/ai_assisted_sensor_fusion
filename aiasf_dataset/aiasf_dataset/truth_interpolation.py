"""Ground-truth pose/twist track built from /gazebo/model_states, with true
linear interpolation at an arbitrary query time (NOT zero-order-hold).

Used ONLY for label computation, evaluated at each raw measurement's own
timestamp (PROJECT_PLAN.md §7A.2/§10.6). Keep this separate from the 50 Hz
zero-order-hold feature timeline built in feature_extraction.py — the two
are deliberately different operations, do not merge them.
"""

import numpy as np

from kalmanfilters.ekf_core import (
    STATE_DIM, X, Y, Z, ROLL, PITCH, YAW, VX, VY, VZ, VROLL, VPITCH, VYAW,
    wrap_angle,
)
from kalmanfilters import ros_helpers as rh


class GroundTruthTrack:
    """Sorted ground-truth samples for one model in /gazebo/model_states.

    Gazebo's ModelStates twist is given in the WORLD frame, but the EKF's
    state (and therefore the sensors' `z`/`H`) represents vx/vy in the BODY
    frame (see ekf_core.py's docstring: "Body-frame velocities are rotated
    into the world frame" by the motion model). Comparing a wheel-odom vx
    measurement against an uncorrected world-frame ground-truth vx would
    silently corrupt every wheel-odom label — so linear velocity is rotated
    into the body frame at load time, using each sample's own yaw.
    """

    def __init__(self, model_states_msgs: list, robot_name: str = 'husky'):
        rows = []
        for stamp, msg in model_states_msgs:
            try:
                i = list(msg.name).index(robot_name)
            except ValueError:
                continue
            p = msg.pose[i].position
            q = msg.pose[i].orientation
            lin = msg.twist[i].linear
            ang = msg.twist[i].angular
            roll, pitch, yaw = rh.quat_to_euler(q.x, q.y, q.z, q.w)

            cy, sy = np.cos(yaw), np.sin(yaw)
            vx_body = cy * lin.x + sy * lin.y
            vy_body = -sy * lin.x + cy * lin.y

            rows.append((stamp, p.x, p.y, p.z, roll, pitch, yaw,
                         vx_body, vy_body, lin.z, ang.x, ang.y, ang.z))

        if not rows:
            raise ValueError(
                f"no /gazebo/model_states samples found for model "
                f"'{robot_name}'")

        rows.sort(key=lambda r: r[0])
        arr = np.array(rows, dtype=float)
        self.t = arr[:, 0]
        self.pos = arr[:, 1:4]          # x, y, z
        self.rpy = arr[:, 4:7]          # roll, pitch, yaw
        self.vel = arr[:, 7:10]         # vx_body, vy_body, vz
        self.ang_vel = arr[:, 10:13]    # vroll, vpitch, vyaw

    @property
    def t_start(self) -> float:
        return float(self.t[0])

    @property
    def t_end(self) -> float:
        return float(self.t[-1])

    def interpolate(self, t: float):
        """Linear interpolation between the two bracketing samples.

        Returns a (STATE_DIM,) array in EkfCore's state order, with
        ax/ay/az set to 0.0 (no sensor currently fuses acceleration against
        ground truth, so these entries are never selected by an H row).
        Returns None if `t` is outside the track's time range.
        """
        if t < self.t[0] or t > self.t[-1]:
            return None

        idx = int(np.searchsorted(self.t, t, side='right'))
        if idx == 0:
            idx = 1
        elif idx >= len(self.t):
            idx = len(self.t) - 1
        i0, i1 = idx - 1, idx
        t0, t1 = self.t[i0], self.t[i1]
        alpha = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)

        pos = self.pos[i0] + (self.pos[i1] - self.pos[i0]) * alpha
        vel = self.vel[i0] + (self.vel[i1] - self.vel[i0]) * alpha
        ang_vel = self.ang_vel[i0] + (self.ang_vel[i1] - self.ang_vel[i0]) * alpha

        rpy0, rpy1 = self.rpy[i0], self.rpy[i1]
        rpy = np.array([
            rpy0[k] + wrap_angle(rpy1[k] - rpy0[k]) * alpha
            for k in range(3)
        ])

        x_true = np.zeros(STATE_DIM)
        x_true[[X, Y, Z]] = pos
        x_true[[ROLL, PITCH, YAW]] = rpy
        x_true[[VX, VY, VZ]] = vel
        x_true[[VROLL, VPITCH, VYAW]] = ang_vel
        return x_true
