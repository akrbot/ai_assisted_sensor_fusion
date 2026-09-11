#!/usr/bin/env python3
"""Real-time localization error vs TIME for Husky.

Companion to realtime_error_plotter (which shows only the instantaneous error
as bars). This node samples every selected EKF estimate against Gazebo ground
truth (/gazebo/model_states) at a fixed rate, keeps the whole history, and
draws it as time series:

  - Position error : Euclidean distance (m) vs time
  - Heading error  : yaw difference (°)  vs time

The history is also the recording: press S to save it to CSV at any time, and
(by default) it is saved automatically when the window closes / on Ctrl+C.
CSV columns (one row per sample, t = seconds since the first sample):

  t_s, gt_x, gt_y, gt_yaw_rad,
  <key>_x, <key>_y, <key>_yaw_rad, <key>_pos_err_m, <key>_hdg_err_deg, ...

A source with no message yet leaves its columns blank for that row.

Time comes from the node clock, so run with use_sim_time:=true alongside
Gazebo to get sim time on the X-axis (the launch file does this by default).
If the sim clock jumps backwards (world reset) the history restarts.

Keys:  C  clear history and restart t = 0 (also clears the recording)
       S  save the recording to CSV now

Params:
  ~robot_name    (default: husky)
  ~sources       (default: ['all'])  which EKF estimates to plot. Valid keys:
                 ekf_lclean, ekf_lnoisy, ekf_gclean, ekf_gnoisy, ekf_lcustom,
                 ekf_gcustom.
  ~gt_topic      (default: /gazebo/model_states)
  ~<key>_topic   per-source topic override (e.g. ~ekf_lclean_topic)
  ~<key>_label   per-source legend name override (e.g. ~ekf_gnoisy_label);
                 defaults to the built-in label, '' also falls back to it.
  ~sample_rate   (default: 20.0)  error samples per second (node clock)
  ~rate          (default: 10.0)  plot refresh rate in Hz
  ~window        (default: 0.0)   seconds of history shown; 0 = whole run.
                 Only affects the view — the recording always keeps it all.
  ~csv_dir       (default: ~/husky_error_logs)  where CSVs are written
  ~save_on_exit  (default: true)  write the CSV when the plotter exits
"""

import csv
import math
import os
import threading
from bisect import bisect_left
from datetime import datetime

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from gazebo_msgs.msg import ModelStates

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from husky_plotter.realtime_error_plotter import (
    ALL_SOURCES, LatestPose, wrap_angle, yaw_from_quaternion)


class ErrorTimeRecorder(Node):
    """Subscribes to GT + EKF odometry and records error samples over time."""

    def __init__(self):
        super().__init__('realtime_error_time_plotter')

        self.declare_parameter('robot_name', 'husky')
        self.declare_parameter('sources', ['all'])
        self.declare_parameter('gt_topic', '/gazebo/model_states')
        for key, label, topic, _ in ALL_SOURCES:
            self.declare_parameter(f'{key}_topic', topic)
            self.declare_parameter(f'{key}_label', label)
        self.declare_parameter('sample_rate', 20.0)
        self.declare_parameter('rate', 10.0)
        self.declare_parameter('window', 0.0)
        self.declare_parameter('csv_dir', '~/husky_error_logs')
        self.declare_parameter('save_on_exit', True)

        self.robot_name = self.get_parameter('robot_name').value
        gt_topic = self.get_parameter('gt_topic').value

        # Resolve which sources to plot, preserving registry order.
        requested = list(self.get_parameter('sources').value)
        valid = {key for key, _, _, _ in ALL_SOURCES}
        if 'all' not in requested:
            unknown = [k for k in requested if k not in valid]
            if unknown:
                self.get_logger().warn(
                    f"unknown source keys ignored: {unknown}; valid: {sorted(valid)}")
        self.sources = []
        for key, label, _, color in ALL_SOURCES:
            if 'all' in requested or key in requested:
                # Legend name; blank in the YAML falls back to the built-in label.
                name = str(self.get_parameter(f'{key}_label').value).strip()
                self.sources.append((key, name or label, color))

        topics = {key: self.get_parameter(f'{key}_topic').value
                  for key, _, _ in self.sources}

        self.gt = LatestPose()
        self.poses = {key: LatestPose() for key, _, _ in self.sources}

        self.create_subscription(ModelStates, gt_topic, self._gt_callback, 10)
        for key, _, _ in self.sources:
            self.create_subscription(
                Odometry, topics[key], self.poses[key].odom_callback, 10)

        # Recording buffers, shared with the GUI thread under self.lock.
        self.lock = threading.Lock()
        self._reset()

        sample_rate = float(self.get_parameter('sample_rate').value)
        self.create_timer(1.0 / sample_rate, self._sample)

        self.get_logger().info(
            "realtime_error_time_plotter: GT='{}' (model '{}'), {} Hz, ".format(
                gt_topic, self.robot_name, sample_rate)
            + ", ".join(f"{k}='{topics[k]}'" for k, _, _ in self.sources))

    def _reset(self):
        """Drop all recorded samples. Caller holds self.lock (or is __init__)."""
        self.t0 = None
        self.t_last = None
        self.rows = []  # full recording, one list per sample (CSV rows)
        # Per-source plot series: only samples where that source had data.
        self.series = {key: ([], [], []) for key, _, _ in self.sources}

    def clear(self):
        with self.lock:
            self._reset()

    def _gt_callback(self, msg):
        try:
            i = msg.name.index(self.robot_name)
        except ValueError:
            now = self.get_clock().now().nanoseconds
            last = getattr(self, '_gt_warn_ns', 0)
            if now - last > 5_000_000_000:
                self.get_logger().warn(
                    f"model '{self.robot_name}' not in /gazebo/model_states")
                self._gt_warn_ns = now
            return
        p = msg.pose[i].position
        q = msg.pose[i].orientation
        self.gt.set(p.x, p.y, yaw_from_quaternion(q))

    def _sample(self):
        gx, gy, g_yaw, g_ok = self.gt.get()
        if not g_ok:
            return
        now = self.get_clock().now().nanoseconds * 1e-9

        with self.lock:
            if self.t_last is not None and now < self.t_last:
                # Sim clock went backwards (Gazebo world reset) — the old
                # history no longer lines up with the new time base.
                self.get_logger().warn(
                    'clock jumped backwards; restarting error history')
                self._reset()
            if self.t0 is None:
                self.t0 = now
            self.t_last = now
            t = now - self.t0

            row = [t, gx, gy, g_yaw]
            for key, _, _ in self.sources:
                x, y, yaw, ok = self.poses[key].get()
                if not ok:
                    row += [''] * 5
                    continue
                p = math.hypot(gx - x, gy - y)
                h = math.degrees(wrap_angle(g_yaw - yaw))
                ts, ps, hs = self.series[key]
                ts.append(t)
                ps.append(p)
                hs.append(h)
                row += [x, y, yaw, p, h]
            self.rows.append(row)

    def snapshot(self, window):
        """Copy of the plot series (last `window` s only if window > 0)."""
        with self.lock:
            out = {}
            for key, (ts, ps, hs) in self.series.items():
                lo = bisect_left(ts, ts[-1] - window) if window > 0 and ts else 0
                out[key] = (ts[lo:], ps[lo:], hs[lo:])
            t_now = (self.t_last - self.t0) if self.t0 is not None else None
            return out, t_now, len(self.rows)

    def save_csv(self):
        """Write the full recording to csv_dir; returns the path or None."""
        with self.lock:
            rows = list(self.rows)
        if not rows:
            self.get_logger().warn('no error samples recorded; CSV not written')
            return None

        csv_dir = os.path.expanduser(str(self.get_parameter('csv_dir').value))
        os.makedirs(csv_dir, exist_ok=True)
        path = os.path.join(
            csv_dir, f"error_time_{datetime.now():%Y%m%d_%H%M%S}.csv")

        header = ['t_s', 'gt_x', 'gt_y', 'gt_yaw_rad']
        for key, _, _ in self.sources:
            header += [f'{key}_x', f'{key}_y', f'{key}_yaw_rad',
                       f'{key}_pos_err_m', f'{key}_hdg_err_deg']
        with open(path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        self.get_logger().info(f'saved {len(rows)} error samples to {path}')
        return path


class ErrorTimeWindow(QtWidgets.QMainWindow):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.rate = float(node.get_parameter('rate').value)
        self.window = float(node.get_parameter('window').value)

        self._build_ui()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self._update)
        self.timer.start(int(1000.0 / self.rate))

    def _build_ui(self):
        pg.setConfigOptions(antialias=True)
        self.setWindowTitle(
            "Husky — localization error vs time  "
            "(C = clear/restart, S = save CSV)")
        self.resize(1100, 750)

        widget = pg.GraphicsLayoutWidget()
        self.setCentralWidget(widget)

        # ── position error vs time ─────────────────────────────────────────
        self._pos_plot = widget.addPlot(row=0, col=0, title="Position error")
        self._pos_plot.setLabel("left", "error", units="m")
        self._pos_plot.setLabel("bottom", "time", units="s")
        self._pos_plot.showGrid(x=True, y=True, alpha=0.3)
        self._pos_plot.addLegend(offset=(10, 10))

        # ── heading error vs time ──────────────────────────────────────────
        widget.nextRow()
        self._hdg_plot = widget.addPlot(row=1, col=0, title="Heading error")
        self._hdg_plot.setLabel("left", "error", units="°")
        self._hdg_plot.setLabel("bottom", "time", units="s")
        self._hdg_plot.showGrid(x=True, y=True, alpha=0.3)
        self._hdg_plot.addLine(y=0, pen=pg.mkPen((120, 120, 120), width=1))
        self._hdg_plot.setXLink(self._pos_plot)

        self._pos_curves = {}
        self._hdg_curves = {}
        for key, label, color in self.node.sources:
            pen = pg.mkPen(color, width=2)
            self._pos_curves[key] = self._pos_plot.plot(pen=pen, name=label)
            self._hdg_curves[key] = self._hdg_plot.plot(pen=pen)

    def _update(self):
        if not rclpy.ok():
            QtWidgets.QApplication.quit()
            return

        series, t_now, n = self.node.snapshot(self.window)
        if t_now is None:
            self._pos_plot.setTitle("Position error  (waiting for ground truth…)")
            return

        for key, (ts, ps, hs) in series.items():
            self._pos_curves[key].setData(ts, ps)
            self._hdg_curves[key].setData(ts, hs)

        if self.window > 0:
            self._pos_plot.setXRange(max(0.0, t_now - self.window), t_now,
                                     padding=0)

        self._pos_plot.setTitle(
            f"Position error  |  t = {t_now:.1f} s, {n} samples")
        self._hdg_plot.setTitle("Heading error")

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_C:
            self.node.clear()
            for curve in (*self._pos_curves.values(), *self._hdg_curves.values()):
                curve.setData([], [])
            self.node.get_logger().info('error history cleared')
        elif event.key() == QtCore.Qt.Key_S:
            self.node.save_csv()
        else:
            super().keyPressEvent(event)


def main(args=None):
    rclpy.init(args=args)
    node = ErrorTimeRecorder()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    app = QtWidgets.QApplication([])
    win = ErrorTimeWindow(node)
    win.show()
    try:
        app.exec_()
    finally:
        if node.get_parameter('save_on_exit').value:
            node.save_csv()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
