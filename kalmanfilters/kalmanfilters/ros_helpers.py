#!/usr/bin/env python3
"""
Helpers that bridge ROS messages and the (z, H, R) interface of EkfCore.

The config arrays use the SAME 15-element boolean layout as robot_localization
(and your existing ekf yaml files), so configs port across directly:

    [x, y, z, roll, pitch, yaw, vx, vy, vz, vroll, vpitch, vyaw, ax, ay, az]
"""

import math

import numpy as np

from .ekf_core import (STATE_DIM, X, Y, Z, ROLL, PITCH, YAW,
                       VX, VY, VZ, VROLL, VPITCH, VYAW, AX, AY, AZ)

# Map a 15-element config to the state indices it enables.
_POSE_INDICES = [X, Y, Z, ROLL, PITCH, YAW]
_TWIST_INDICES = [VX, VY, VZ, VROLL, VPITCH, VYAW]
_ACCEL_INDICES = [AX, AY, AZ]


def quat_to_euler(qx, qy, qz, qw):
    """Quaternion -> (roll, pitch, yaw)."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def euler_to_quat(roll, pitch, yaw):
    """(roll, pitch, yaw) -> quaternion (x, y, z, w)."""
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qx, qy, qz, qw


def _selector_rows(state_indices):
    """Build H rows that select the given state indices."""
    rows = []
    for idx in state_indices:
        row = np.zeros(STATE_DIM)
        row[idx] = 1.0
        rows.append(row)
    return rows


def measurement_from_odom(msg, config, default_pose_cov, default_twist_cov):
    """Build (z, H, R) from a nav_msgs/Odometry given a 15-bool config.

    Pose is taken in the message frame; twist is body-frame. We only fuse the
    components flagged True in config. Covariance comes from the message; where
    a diagonal entry is non-positive we fall back to the supplied default.
    """
    pose_cov = np.array(msg.pose.covariance).reshape(6, 6)
    twist_cov = np.array(msg.twist.covariance).reshape(6, 6)

    roll, pitch, yaw = quat_to_euler(
        msg.pose.pose.orientation.x, msg.pose.pose.orientation.y,
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w)
    pose_vals = [msg.pose.pose.position.x, msg.pose.pose.position.y,
                 msg.pose.pose.position.z, roll, pitch, yaw]
    twist_vals = [msg.twist.twist.linear.x, msg.twist.twist.linear.y,
                  msg.twist.twist.linear.z, msg.twist.twist.angular.x,
                  msg.twist.twist.angular.y, msg.twist.twist.angular.z]

    z, rows, variances = [], [], []
    for k in range(6):           # pose block: config indices 0..5
        if config[k]:
            z.append(pose_vals[k])
            rows.append(_selector_rows([_POSE_INDICES[k]])[0])
            c = pose_cov[k, k]
            variances.append(c if c > 0.0 else default_pose_cov)
    for k in range(6):           # twist block: config indices 6..11
        if config[6 + k]:
            z.append(twist_vals[k])
            rows.append(_selector_rows([_TWIST_INDICES[k]])[0])
            c = twist_cov[k, k]
            variances.append(c if c > 0.0 else default_twist_cov)

    if not z:
        return None
    H = np.array(rows)
    R = np.diag(variances)
    return np.array(z), H, R


def measurement_from_imu(msg, config, default_orient_cov, default_avel_cov,
                         default_accel_cov):
    """Build (z, H, R) from a sensor_msgs/Imu given a 15-bool config.

    Only orientation (roll/pitch/yaw -> config 3,4,5), angular velocity
    (config 9,10,11) and linear acceleration (config 12,13,14) are meaningful.
    """
    roll, pitch, yaw = quat_to_euler(
        msg.orientation.x, msg.orientation.y,
        msg.orientation.z, msg.orientation.w)
    orient_cov = np.array(msg.orientation_covariance).reshape(3, 3)
    avel_cov = np.array(msg.angular_velocity_covariance).reshape(3, 3)
    accel_cov = np.array(msg.linear_acceleration_covariance).reshape(3, 3)

    orient_vals = [roll, pitch, yaw]
    avel_vals = [msg.angular_velocity.x, msg.angular_velocity.y,
                 msg.angular_velocity.z]
    accel_vals = [msg.linear_acceleration.x, msg.linear_acceleration.y,
                  msg.linear_acceleration.z]

    z, rows, variances = [], [], []
    for k in range(3):           # orientation -> config 3,4,5
        if config[3 + k]:
            z.append(orient_vals[k])
            rows.append(_selector_rows([_POSE_INDICES[3 + k]])[0])
            c = orient_cov[k, k]
            variances.append(c if c > 0.0 else default_orient_cov)
    for k in range(3):           # angular velocity -> config 9,10,11
        if config[9 + k]:
            z.append(avel_vals[k])
            rows.append(_selector_rows([_TWIST_INDICES[3 + k]])[0])
            c = avel_cov[k, k]
            variances.append(c if c > 0.0 else default_avel_cov)
    for k in range(3):           # linear accel -> config 12,13,14
        if config[12 + k]:
            z.append(accel_vals[k])
            rows.append(_selector_rows([_ACCEL_INDICES[k]])[0])
            c = accel_cov[k, k]
            variances.append(c if c > 0.0 else default_accel_cov)

    if not z:
        return None
    H = np.array(rows)
    R = np.diag(variances)
    return np.array(z), H, R
