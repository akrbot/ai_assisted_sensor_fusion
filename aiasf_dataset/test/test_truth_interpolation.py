"""Pure-Python tests for GroundTruthTrack (no ROS/bag required). Uses
lightweight stand-ins for gazebo_msgs/ModelStates fields instead of the real
message class, so these tests run without a sourced ROS environment."""

import math

from kalmanfilters import ros_helpers as rh
from aiasf_dataset.truth_interpolation import GroundTruthTrack


class _V:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


class _Q:
    def __init__(self, x, y, z, w):
        self.x, self.y, self.z, self.w = x, y, z, w


class _Pose:
    def __init__(self, position, orientation):
        self.position = position
        self.orientation = orientation


class _Twist:
    def __init__(self, linear, angular):
        self.linear = linear
        self.angular = angular


class _ModelStates:
    def __init__(self, name, pose, twist):
        self.name = name
        self.pose = pose
        self.twist = twist


def _sample(t, x, y, yaw, vx=0.0, vy=0.0, vyaw=0.0):
    qx, qy, qz, qw = rh.euler_to_quat(0.0, 0.0, yaw)
    msg = _ModelStates(
        name=['husky'],
        pose=[_Pose(_V(x, y, 0.0), _Q(qx, qy, qz, qw))],
        twist=[_Twist(_V(vx, vy, 0.0), _V(0.0, 0.0, vyaw))],
    )
    return (t, msg)


def test_linear_position_interpolation():
    samples = [_sample(0.0, 0.0, 0.0, 0.0), _sample(2.0, 10.0, 0.0, 0.0)]
    track = GroundTruthTrack(samples, robot_name='husky')
    x_true = track.interpolate(1.0)
    assert abs(x_true[0] - 5.0) < 1e-9   # X index = 0


def test_out_of_range_returns_none():
    samples = [_sample(0.0, 0.0, 0.0, 0.0), _sample(2.0, 10.0, 0.0, 0.0)]
    track = GroundTruthTrack(samples, robot_name='husky')
    assert track.interpolate(5.0) is None
    assert track.interpolate(-1.0) is None


def test_yaw_wraps_through_pi_not_zero():
    """yaw going 3.0 -> -3.0 rad should interpolate THROUGH pi, not through 0
    (a naive (3.0 + -3.0) / 2 = 0.0 would be wrong)."""
    samples = [_sample(0.0, 0.0, 0.0, 3.0), _sample(2.0, 0.0, 0.0, -3.0)]
    track = GroundTruthTrack(samples, robot_name='husky')
    x_true = track.interpolate(1.0)
    yaw_mid = x_true[5]  # YAW index = 5
    assert abs(abs(yaw_mid) - math.pi) < 1e-6


def test_body_frame_velocity_rotation():
    """At yaw=pi/2, world-frame forward motion (world vx) must appear as
    body-frame vy, not vx — confirms the world->body rotation is applied
    (a sensor's vx is measured in the BODY frame, but Gazebo's ModelStates
    twist is in the WORLD frame; see GroundTruthTrack's docstring)."""
    samples = [_sample(0.0, 0.0, 0.0, math.pi / 2, vx=1.0, vy=0.0)]
    track = GroundTruthTrack(samples, robot_name='husky')
    x_true = track.interpolate(0.0)
    assert abs(x_true[6]) < 1e-9              # VX (body) ~= 0
    assert abs(x_true[7] - (-1.0)) < 1e-6     # VY (body) ~= -1.0


def test_unknown_robot_name_raises():
    samples = [_sample(0.0, 0.0, 0.0, 0.0)]
    try:
        GroundTruthTrack(samples, robot_name='not_husky')
        assert False, "expected ValueError"
    except ValueError:
        pass
