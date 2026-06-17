#!/usr/bin/env python3
"""Real-time localization error plotter for Husky.

Compares the four EKF estimates against Gazebo ground truth
(/gazebo/model_states):

  - EKF local clean   (/odometry/ekf_clean)          green
  - EKF local noisy    (/odometry/ekf_noisy)          magenta
  - EKF global clean   (/odometry/ekf_global_clean)   cyan
  - EKF global noisy   (/odometry/ekf_global_noisy)   purple

Shows two bar-chart subplots, one bar per source (source labels on the
X-axis), with bar height = the instantaneous error at the current sample:

  - Position error : Euclidean distance (m) for each source
  - Heading error  : yaw difference (°)  for each source

For each source two grouped bars are drawn: the bright bar is the
instantaneous error and the dimmer bar beside it is the RMSE over a
rolling window. Each bar is labelled with its value, and the worst
(largest magnitude) instantaneous source is flagged with a star marker.

Params:
  ~robot_name                (default: husky)
  ~sources                   (default: ['all'])  which EKF estimates to plot.
                             Valid keys: ekf_lclean, ekf_lnoisy,
                             ekf_gclean, ekf_gnoisy, ekf_lcustom,
                             ekf_gcustom. Use ['all'] for everything.
  ~gt_topic                  (default: /gazebo/model_states)
  ~<key>_topic               per-source topic override (e.g. ~ekf_lclean_topic)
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


# Source key → (display label, default topic, colour). Order defines plot/legend
# order. Each source's topic is overridable via the ~<key>_topic parameter,
# matching the convention used by the path plotter so both configs share keys.
ALL_SOURCES = [
    ('ekf_lclean',  'EKF local clean',     '/odometry/ekf_clean',        ( 50, 200,  90)),  # green
    ('ekf_lnoisy',  'EKF local noisy',     '/odometry/ekf_noisy',        (210,  50, 200)),  # magenta
    ('ekf_gclean',  'EKF global clean',    '/odometry/ekf_global_clean', ( 30, 200, 210)),  # cyan
    ('ekf_gnoisy',  'EKF global noisy',    '/odometry/ekf_global_noisy', (150,  80, 220)),  # purple
    ('ekf_lcustom', 'EKF local (custom)',  '/odometry/ekf_local',        (235, 220,  40)),  # yellow
    ('ekf_gcustom', 'EKF global (custom)', '/odometry/ekf_global',       (245, 245, 245)),  # white
]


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


# Number of seconds of history used to compute the rolling RMSE bars.
RMSE_WINDOW_SECS = 20.0

# Peak-hold window: each bar's marker shows the max value over the last N secs.
PEAK_WINDOW_SECS = 3.0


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
        for key, _, topic, _ in ALL_SOURCES:
            self.declare_parameter(f'{key}_topic', topic)
        self.declare_parameter('rate', 30.0)

        self.robot_name = self.get_parameter('robot_name').value
        gt_topic        = self.get_parameter('gt_topic').value

        # Resolve which sources to plot, preserving registry order.
        requested = list(self.get_parameter('sources').value)
        valid = {key for key, _, _, _ in ALL_SOURCES}
        if 'all' not in requested:
            unknown = [k for k in requested if k not in valid]
            if unknown:
                self.get_logger().warn(
                    f"unknown source keys ignored: {unknown}; valid: {sorted(valid)}")
        self.sources = [
            (key, label, color) for key, label, _, color in ALL_SOURCES
            if 'all' in requested or key in requested
        ]

        topics = {key: self.get_parameter(f'{key}_topic').value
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

        # Per-source rolling history of (pos_err, hdg_err) for the RMSE bars.
        maxlen = max(1, int(self.rate * RMSE_WINDOW_SECS))
        self._hist = {key: deque(maxlen=maxlen)
                      for key, _, _ in node.sources}

        # Per-source peak-hold history of (t, pos_err, hdg_err) over PEAK_WINDOW.
        self._peak = {key: deque() for key, _, _ in node.sources}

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

        # Two grouped bars per source: instantaneous (left, bright) and RMSE
        # (right, dimmer). Tick labels sit at the group centre (integer index).
        self._keys = [key for key, _, _ in self.node.sources]
        self._xs = list(range(len(self._keys)))
        self._x_inst = [i - 0.16 for i in self._xs]
        self._x_rmse = [i + 0.16 for i in self._xs]
        self._bw = 0.3
        ticks = [list(enumerate(label for _, label, _ in self.node.sources))]

        # Bright brushes for the instantaneous bars, dim ones for the RMSE bars.
        brushes = [pg.mkBrush(c[0], c[1], c[2], 220)
                   for _, _, c in self.node.sources]
        rmse_brushes = [pg.mkBrush(c[0], c[1], c[2], 90)
                        for _, _, c in self.node.sources]

        # ── position error subplot ─────────────────────────────────────────
        self._pos_plot = widget.addPlot(row=0, col=0, title="Position error")
        self._pos_plot.setLabel("left", "error", units="m")
        self._pos_plot.showGrid(x=False, y=True, alpha=0.3)
        self._pos_plot.getAxis("bottom").setTicks(ticks)
        self._pos_plot.setXRange(-0.5, len(self._keys) - 0.5)
        self._pos_plot.setYRange(0, 1.0)
        self._pos_bars = pg.BarGraphItem(
            x=self._x_inst, height=[0] * len(self._xs), width=self._bw,
            pen=None, brushes=brushes)
        self._pos_plot.addItem(self._pos_bars)
        self._pos_rmse_bars = pg.BarGraphItem(
            x=self._x_rmse, height=[0] * len(self._xs), width=self._bw,
            pen=None, brushes=rmse_brushes)
        self._pos_plot.addItem(self._pos_rmse_bars)
        # Value labels above each position bar.
        self._pos_txt = []
        for x, (_, _, c) in zip(self._xs, self.node.sources):
            t = pg.TextItem(color=c, anchor=(0.5, 1.0))
            self._pos_plot.addItem(t)
            self._pos_txt.append(t)
        # Per-bar peak-hold markers (max over the last PEAK_WINDOW_SECS).
        self._pos_peak = pg.ScatterPlotItem(
            size=12, pen=pg.mkPen('w', width=2), brush=None, symbol='t1')
        self._pos_plot.addItem(self._pos_peak)
        # Marker on the worst (max) source.
        self._pos_max_dot = pg.ScatterPlotItem(
            size=14, pen=pg.mkPen('w', width=2), brush=None, symbol='star')
        self._pos_plot.addItem(self._pos_max_dot)

        # ── heading error subplot ──────────────────────────────────────────
        widget.nextRow()
        self._hdg_plot = widget.addPlot(row=1, col=0, title="Heading error")
        self._hdg_plot.setLabel("left", "error", units="°")
        self._hdg_plot.showGrid(x=False, y=True, alpha=0.3)
        self._hdg_plot.getAxis("bottom").setTicks(ticks)
        self._hdg_plot.setXRange(-0.5, len(self._keys) - 0.5)
        self._hdg_plot.setYRange(-30, 30)
        self._hdg_plot.addLine(y=0, pen=pg.mkPen((120, 120, 120), width=1))
        self._hdg_bars = pg.BarGraphItem(
            x=self._x_inst, height=[0] * len(self._xs), width=self._bw,
            pen=None, brushes=brushes)
        self._hdg_plot.addItem(self._hdg_bars)
        # RMSE is unsigned; draw it as a magnitude bar from zero.
        self._hdg_rmse_bars = pg.BarGraphItem(
            x=self._x_rmse, height=[0] * len(self._xs), width=self._bw,
            pen=None, brushes=rmse_brushes)
        self._hdg_plot.addItem(self._hdg_rmse_bars)
        self._hdg_txt = []
        for x, (_, _, c) in zip(self._xs, self.node.sources):
            t = pg.TextItem(color=c, anchor=(0.5, 1.0))
            self._hdg_plot.addItem(t)
            self._hdg_txt.append(t)
        self._hdg_peak = pg.ScatterPlotItem(
            size=12, pen=pg.mkPen('w', width=2), brush=None, symbol='t1')
        self._hdg_plot.addItem(self._hdg_peak)
        self._hdg_max_dot = pg.ScatterPlotItem(
            size=14, pen=pg.mkPen('w', width=2), brush=None, symbol='star')
        self._hdg_plot.addItem(self._hdg_max_dot)

    def _update(self):
        if not rclpy.ok():
            QtWidgets.QApplication.quit()
            return

        gx, gy, g_yaw, g_ok = self.node.gt.get()
        if not g_ok:
            return

        now = time.monotonic()
        cutoff = now - PEAK_WINDOW_SECS

        # Instantaneous error per source, rolling RMSE, and 3 s peak-hold.
        pos_vals = []
        hdg_vals = []
        pos_rmse = []
        hdg_rmse = []
        pos_peak = []
        hdg_peak = []
        for key, _, _ in self.node.sources:
            x, y, yaw, ok = self.node.poses[key].get()
            if ok:
                p = math.sqrt((gx - x) ** 2 + (gy - y) ** 2)
                h = math.degrees(wrap_angle(g_yaw - yaw))
                self._hist[key].append((p, h))
                self._peak[key].append((now, p, h))
            else:
                p = h = 0.0
            pos_vals.append(p)
            hdg_vals.append(h)
            hist = self._hist[key]
            pos_rmse.append(rmse([e[0] for e in hist]))
            hdg_rmse.append(rmse([e[1] for e in hist]))

            # Drop peak samples older than the 3 s window, then take the max.
            pk = self._peak[key]
            while pk and pk[0][0] < cutoff:
                pk.popleft()
            pos_peak.append(max((e[1] for e in pk), default=p))
            hdg_peak.append(max((e[2] for e in pk), key=abs, default=h))

        self._pos_bars.setOpts(x=self._x_inst, height=pos_vals)
        self._pos_rmse_bars.setOpts(x=self._x_rmse, height=pos_rmse)
        self._hdg_bars.setOpts(x=self._x_inst, height=hdg_vals)
        self._hdg_rmse_bars.setOpts(x=self._x_rmse, height=hdg_rmse)

        # 3 s peak-hold markers, one above each instantaneous bar.
        self._pos_peak.setData(self._x_inst, pos_peak)
        self._hdg_peak.setData(self._x_inst, hdg_peak)

        # Value labels: instantaneous + RMSE + 3 s peak.
        for t, x, v, r, pk in zip(
                self._pos_txt, self._xs, pos_vals, pos_rmse, pos_peak):
            t.setText(f"{v:.3f}\nrmse {r:.3f}\npeak {pk:.3f}")
            t.setPos(x, max(v, r, pk))
        for t, x, v, r, pk in zip(
                self._hdg_txt, self._xs, hdg_vals, hdg_rmse, hdg_peak):
            t.setText(f"{v:.2f}\nrmse {r:.2f}\npeak {pk:.2f}")
            t.setAnchor((0.5, 1.0 if v >= 0 else 0.0))
            t.setPos(x, v)

        # Mark the worst source (largest magnitude) in each subplot.
        pi = max(self._xs, key=lambda i: pos_vals[i])
        self._pos_max_dot.setData([self._x_inst[pi]], [pos_vals[pi]])
        hi = max(self._xs, key=lambda i: abs(hdg_vals[i]))
        self._hdg_max_dot.setData([self._x_inst[hi]], [hdg_vals[hi]])

        max_pos = max(0.05, max(pos_vals), max(pos_rmse), max(pos_peak))
        max_hdg = max(5.0, max(abs(v) for v in hdg_vals), max(hdg_rmse),
                      max(abs(v) for v in hdg_peak))
        self._pos_plot.setYRange(0, max_pos * 1.25)
        self._hdg_plot.setYRange(-max_hdg * 1.25, max_hdg * 1.25)

        self._pos_plot.setTitle(
            f"Position error  (bright = instant, dim = RMSE)  |  worst: "
            f"{self.node.sources[pi][1]} {pos_vals[pi]:.3f} m")
        self._hdg_plot.setTitle(
            f"Heading error  (bright = instant, dim = RMSE)  |  worst: "
            f"{self.node.sources[hi][1]} {hdg_vals[hi]:.2f}°")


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
