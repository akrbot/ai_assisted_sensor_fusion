#!/usr/bin/env python3
"""Real-time localization error plotter for Husky.

Compares the four EKF estimates against Gazebo ground truth
(/gazebo/model_states):

  - EKF local clean   (/odometry/ekf_clean)          green
  - EKF local noisy    (/odometry/ekf_noisy)          magenta
  - EKF global clean   (/odometry/ekf_global_clean)   cyan
  - EKF global noisy   (/odometry/ekf_global_noisy)   purple

Shows two subplots:

  - Position error : Euclidean distance (m) for each source + window RMSE
  - Heading error  : yaw difference (°)  for each source + window RMSE ±band

The X-axis is a fixed 20-second rolling time window. RMSE is computed
over only the visible samples, so it reflects recent performance.

Params:
  ~robot_name                (default: husky)
  ~sources                   (default: ['all'])  which EKF estimates to plot.
                             Valid keys: local_clean, local_noisy,
                             global_clean, global_noisy, local_custom,
                             global_custom. Use ['all'] for everything.
  ~gt_topic                  (default: /gazebo/model_states)
  ~ekf_clean_topic           (default: /odometry/ekf_clean)
  ~ekf_noisy_topic           (default: /odometry/ekf_noisy)
  ~ekf_global_clean_topic    (default: /odometry/ekf_global_clean)
  ~ekf_global_noisy_topic    (default: /odometry/ekf_global_noisy)
  ~rate                      (default: 30.0)   refresh rate in Hz
"""

import math
import time
import threading
from collections import deque

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from gazebo_msgs.msg import ModelStates

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets


WINDOW_SECS = 20.0

# Source key → (display label, colour). Order defines plot/legend order.
# Each key also maps to its topic parameter (see TOPIC_PARAM below).
ALL_SOURCES = [
    ('local_clean',  'EKF local clean',  ( 50, 200,  90)),  # green
    ('local_noisy',  'EKF local noisy',  (210,  50, 200)),  # magenta
    ('global_clean', 'EKF global clean', ( 30, 200, 210)),  # cyan
    ('global_noisy', 'EKF global noisy', (150,  80, 220)),  # purple
    ('local_custom',  'EKF local (custom)',  (235, 220,  40)),  # yellow
    ('global_custom', 'EKF global (custom)', (245, 245, 245)),  # white
]

# key → topic-parameter name.
TOPIC_PARAM = {
    'local_clean':  'ekf_clean_topic',
    'local_noisy':  'ekf_noisy_topic',
    'global_clean': 'ekf_global_clean_topic',
    'global_noisy': 'ekf_global_noisy_topic',
    'local_custom':  'ekf_local_custom_topic',
    'global_custom': 'ekf_global_custom_topic',
}


def yaw_from_quaternion(q):
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def rmse(vals):
    if not vals:
        return 0.0
    return math.sqrt(sum(v ** 2 for v in vals) / len(vals))


class LatestPose:
    """Thread-safe holder for the latest (x, y, yaw) of one source."""

    def __init__(self):
        self.lock = threading.Lock()
        self.have_data = False
        self.x = self.y = self.yaw = 0.0

    def set(self, x, y, yaw):
        with self.lock:
            self.x, self.y, self.yaw = x, y, yaw
            self.have_data = True

    def odom_callback(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.set(p.x, p.y, yaw_from_quaternion(q))

    def get(self):
        with self.lock:
            return (self.x, self.y, self.yaw, self.have_data)


class RealtimeErrorPlotter(Node):
    def __init__(self):
        super().__init__('realtime_error_plotter')

        self.declare_parameter('robot_name', 'husky')
        self.declare_parameter('sources', ['all'])
        self.declare_parameter('gt_topic',   '/gazebo/model_states')
        self.declare_parameter('ekf_clean_topic',        '/odometry/ekf_clean')
        self.declare_parameter('ekf_noisy_topic',        '/odometry/ekf_noisy')
        self.declare_parameter('ekf_global_clean_topic', '/odometry/ekf_global_clean')
        self.declare_parameter('ekf_global_noisy_topic', '/odometry/ekf_global_noisy')
        self.declare_parameter('ekf_local_custom_topic',  '/odometry/ekf_local')
        self.declare_parameter('ekf_global_custom_topic', '/odometry/ekf_global')
        self.declare_parameter('rate', 30.0)

        self.robot_name = self.get_parameter('robot_name').value
        gt_topic        = self.get_parameter('gt_topic').value

        # Resolve which sources to plot, preserving registry order.
        requested = list(self.get_parameter('sources').value)
        valid = {key for key, _, _ in ALL_SOURCES}
        if 'all' not in requested:
            unknown = [k for k in requested if k not in valid]
            if unknown:
                self.get_logger().warn(
                    f"unknown source keys ignored: {unknown}; valid: {sorted(valid)}")
        self.sources = [
            (key, label, color) for key, label, color in ALL_SOURCES
            if 'all' in requested or key in requested
        ]

        topics = {key: self.get_parameter(TOPIC_PARAM[key]).value
                  for key, _, _ in self.sources}

        self.gt = LatestPose()
        self.poses = {key: LatestPose() for key, _, _ in self.sources}

        self.create_subscription(ModelStates, gt_topic, self._gt_callback, 10)
        for key, _, _ in self.sources:
            self.create_subscription(
                Odometry, topics[key], self.poses[key].odom_callback, 10)

        self.get_logger().info(
            "realtime_error_plotter: GT='{}' (model '{}'), ".format(
                gt_topic, self.robot_name)
            + ", ".join(f"{k}='{topics[k]}'" for k, _, _ in self.sources)
        )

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


class ErrorPlotWindow(QtWidgets.QMainWindow):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.rate = float(node.get_parameter('rate').value)

        # Rolling buffer entries: (t, {key: (pos_err, hdg_err) or None})
        self._buf: deque = deque()

        self._build_ui()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self._update)
        self.timer.start(int(1000.0 / self.rate))

    def _build_ui(self):
        pg.setConfigOptions(antialias=True)
        self.setWindowTitle(
            "Husky — localization error (local vs global, clean vs noisy EKF vs GT)")
        self.resize(1100, 750)

        widget = pg.GraphicsLayoutWidget()
        self.setCentralWidget(widget)

        # ── position error subplot ─────────────────────────────────────────
        self._pos_plot = widget.addPlot(row=0, col=0, title="Position error")
        self._pos_plot.setLabel("left",   "error", units="m")
        self._pos_plot.setLabel("bottom", "time",  units="s")
        self._pos_plot.showGrid(x=True, y=True, alpha=0.3)
        self._pos_plot.setXRange(0, WINDOW_SECS)
        self._pos_plot.setYRange(0, 1.0)
        self._pos_plot.addLegend(offset=(10, 10))

        # ── heading error subplot ──────────────────────────────────────────
        widget.nextRow()
        self._hdg_plot = widget.addPlot(row=1, col=0, title="Heading error")
        self._hdg_plot.setLabel("left",   "error", units="°")
        self._hdg_plot.setLabel("bottom", "time",  units="s")
        self._hdg_plot.showGrid(x=True, y=True, alpha=0.3)
        self._hdg_plot.setXRange(0, WINDOW_SECS)
        self._hdg_plot.setYRange(-30, 30)
        self._hdg_plot.addLine(y=0, pen=pg.mkPen((120, 120, 120), width=1))
        self._hdg_plot.addLegend(offset=(10, 10))

        # Per-source curves: position line + RMSE line, heading line + ±RMSE band.
        self._pos_line = {}
        self._pos_rmse = {}
        self._hdg_line = {}
        self._hdg_rmse_pos = {}
        self._hdg_rmse_neg = {}
        for key, label, color in self.node.sources:
            self._pos_line[key] = self._pos_plot.plot(
                pen=pg.mkPen(color, width=1), name=label)
            self._pos_rmse[key] = self._pos_plot.plot(
                pen=pg.mkPen(color, width=2, style=QtCore.Qt.DashLine),
                name=f"{label} RMSE")
            self._hdg_line[key] = self._hdg_plot.plot(
                pen=pg.mkPen(color, width=1), name=label)
            self._hdg_rmse_pos[key] = self._hdg_plot.plot(
                pen=pg.mkPen(color, width=2, style=QtCore.Qt.DashLine))
            self._hdg_rmse_neg[key] = self._hdg_plot.plot(
                pen=pg.mkPen(color, width=2, style=QtCore.Qt.DashLine))

    def _update(self):
        if not rclpy.ok():
            QtWidgets.QApplication.quit()
            return

        gx, gy, g_yaw, g_ok = self.node.gt.get()
        if not g_ok:
            return

        now = time.monotonic()

        sample = {}
        for key, _, _ in self.node.sources:
            x, y, yaw, ok = self.node.poses[key].get()
            if ok:
                pos = math.sqrt((gx - x) ** 2 + (gy - y) ** 2)
                hdg = math.degrees(wrap_angle(g_yaw - yaw))
                sample[key] = (pos, hdg)
            else:
                sample[key] = None
        self._buf.append((now, sample))

        # Drop samples older than the rolling window.
        cutoff = now - WINDOW_SECS
        while self._buf and self._buf[0][0] < cutoff:
            self._buf.popleft()
        if not self._buf:
            return

        t0 = self._buf[0][0]

        # Split buffer into per-source time + value lists (skip None entries).
        ts = {key: [] for key, _, _ in self.node.sources}
        v_pos = {key: [] for key, _, _ in self.node.sources}
        v_hdg = {key: [] for key, _, _ in self.node.sources}
        for t, sm in self._buf:
            rel = t - t0
            for key, _, _ in self.node.sources:
                if sm[key] is not None:
                    ts[key].append(rel)
                    v_pos[key].append(sm[key][0])
                    v_hdg[key].append(sm[key][1])

        max_pos = 0.05
        max_hdg = 5.0
        pos_titles = []
        hdg_titles = []
        for key, label, _ in self.node.sources:
            if not ts[key]:
                continue
            r_pos = rmse(v_pos[key])
            r_hdg = rmse(v_hdg[key])

            self._pos_line[key].setData(ts[key], v_pos[key])
            self._pos_rmse[key].setData([ts[key][0], ts[key][-1]], [r_pos, r_pos])

            self._hdg_line[key].setData(ts[key], v_hdg[key])
            self._hdg_rmse_pos[key].setData([ts[key][0], ts[key][-1]], [ r_hdg,  r_hdg])
            self._hdg_rmse_neg[key].setData([ts[key][0], ts[key][-1]], [-r_hdg, -r_hdg])

            max_pos = max(max_pos, max(v_pos[key]), r_pos)
            max_hdg = max(max_hdg, max(abs(e) for e in v_hdg[key]), r_hdg)
            pos_titles.append(f"{label}: {r_pos:.3f} m")
            hdg_titles.append(f"{label}: {r_hdg:.2f}°")

        self._pos_plot.setXRange(0, WINDOW_SECS)
        self._pos_plot.setYRange(0, max_pos * 1.15)
        self._pos_plot.setTitle("Position error  |  " + "   ".join(pos_titles))

        self._hdg_plot.setXRange(0, WINDOW_SECS)
        self._hdg_plot.setYRange(-max_hdg * 1.15, max_hdg * 1.15)
        self._hdg_plot.setTitle("Heading error  |  " + "   ".join(hdg_titles))


def main(args=None):
    rclpy.init(args=args)
    node = RealtimeErrorPlotter()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    app = QtWidgets.QApplication([])
    win = ErrorPlotWindow(node)
    win.show()
    try:
        app.exec_()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
