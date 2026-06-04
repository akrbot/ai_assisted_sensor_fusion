#!/usr/bin/env python3
"""Real-time localization error plotter for Husky.

Compares wheel odometry (/wheel/odom), noisy wheel odometry (/wheel/odom_noisy),
and local EKF (/odometry/local) against Gazebo ground truth (/gazebo/model_states).
Shows two subplots:

  - Position error : Euclidean distance (m) for each source + window RMSE
  - Heading error  : yaw difference (°)  for each source + window RMSE ±band

The X-axis is a fixed 20-second rolling time window. RMSE is computed
over only the visible samples, so it reflects recent performance.

Params:
  ~robot_name             (default: husky)
  ~gt_topic               (default: /gazebo/model_states)
  ~wheel_odom_topic       (default: /wheel/odom)
  ~local_topic            (default: /odometry/local)
  ~noisy_odom_topic       (default: /wheel/odom_noisy)
  ~rate                   (default: 30.0)   refresh rate in Hz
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

        self.declare_parameter('robot_name',       'husky')
        self.declare_parameter('gt_topic',         '/gazebo/model_states')
        self.declare_parameter('wheel_odom_topic', '/wheel/odom')
        self.declare_parameter('local_topic',      '/odometry/local')
        self.declare_parameter('noisy_odom_topic', '/wheel/odom_noisy')
        self.declare_parameter('rate', 30.0)

        self.robot_name     = self.get_parameter('robot_name').value
        gt_topic            = self.get_parameter('gt_topic').value
        wheel_odom_topic    = self.get_parameter('wheel_odom_topic').value
        local_topic         = self.get_parameter('local_topic').value
        noisy_odom_topic    = self.get_parameter('noisy_odom_topic').value

        self.gt         = LatestPose()
        self.wheel_odom = LatestPose()
        self.local      = LatestPose()
        self.noisy_odom = LatestPose()

        self.create_subscription(ModelStates, gt_topic,          self._gt_callback,              10)
        self.create_subscription(Odometry,    wheel_odom_topic,  self.wheel_odom.odom_callback,  10)
        self.create_subscription(Odometry,    local_topic,       self.local.odom_callback,        10)
        self.create_subscription(Odometry,    noisy_odom_topic,  self.noisy_odom.odom_callback,  10)

        self.get_logger().info(
            f"realtime_error_plotter: GT='{gt_topic}' (model '{self.robot_name}'), "
            f"wheel_odom='{wheel_odom_topic}', local='{local_topic}', "
            f"noisy_odom='{noisy_odom_topic}'"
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
    ODOM_COLOR  = (235, 130,  40)   # orange — clean wheel odom
    EKF_COLOR   = ( 50, 200,  90)   # green  — EKF local
    NOISY_COLOR = (220,  60,  60)   # red    — noisy wheel odom

    def __init__(self, node):
        super().__init__()
        self.node = node
        self.rate = float(node.get_parameter('rate').value)

        # Rolling buffer entries: (t, pos_odom, hdg_odom, pos_ekf, hdg_ekf, pos_noisy, hdg_noisy)
        # None values when a source has no data yet.
        self._buf: deque = deque()

        self._build_ui()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self._update)
        self.timer.start(int(1000.0 / self.rate))

    def _build_ui(self):
        pg.setConfigOptions(antialias=True)
        self.setWindowTitle("Husky — localization error (wheel/odom vs noisy odom vs EKF local vs GT)")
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
        leg = self._pos_plot.addLegend(offset=(10, 10))

        self._pos_odom       = self._pos_plot.plot(
            pen=pg.mkPen(self.ODOM_COLOR,  width=1), name="wheel odom (clean)")
        self._pos_ekf        = self._pos_plot.plot(
            pen=pg.mkPen(self.EKF_COLOR,   width=1), name="EKF local")
        self._pos_noisy      = self._pos_plot.plot(
            pen=pg.mkPen(self.NOISY_COLOR, width=1), name="wheel odom (noisy)")
        self._pos_odom_rmse  = self._pos_plot.plot(
            pen=pg.mkPen(self.ODOM_COLOR,  width=2,
                         style=QtCore.Qt.DashLine), name="odom RMSE")
        self._pos_ekf_rmse   = self._pos_plot.plot(
            pen=pg.mkPen(self.EKF_COLOR,   width=2,
                         style=QtCore.Qt.DashLine), name="EKF RMSE")
        self._pos_noisy_rmse = self._pos_plot.plot(
            pen=pg.mkPen(self.NOISY_COLOR, width=2,
                         style=QtCore.Qt.DashLine), name="noisy RMSE")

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

        self._hdg_odom           = self._hdg_plot.plot(
            pen=pg.mkPen(self.ODOM_COLOR,  width=1), name="wheel odom (clean)")
        self._hdg_ekf            = self._hdg_plot.plot(
            pen=pg.mkPen(self.EKF_COLOR,   width=1), name="EKF local")
        self._hdg_noisy          = self._hdg_plot.plot(
            pen=pg.mkPen(self.NOISY_COLOR, width=1), name="wheel odom (noisy)")
        # ±RMSE bands drawn as pairs of dashed lines
        self._hdg_odom_rmse_pos  = self._hdg_plot.plot(
            pen=pg.mkPen(self.ODOM_COLOR,  width=2, style=QtCore.Qt.DashLine),
            name="odom RMSE")
        self._hdg_odom_rmse_neg  = self._hdg_plot.plot(
            pen=pg.mkPen(self.ODOM_COLOR,  width=2, style=QtCore.Qt.DashLine))
        self._hdg_ekf_rmse_pos   = self._hdg_plot.plot(
            pen=pg.mkPen(self.EKF_COLOR,   width=2, style=QtCore.Qt.DashLine),
            name="EKF RMSE")
        self._hdg_ekf_rmse_neg   = self._hdg_plot.plot(
            pen=pg.mkPen(self.EKF_COLOR,   width=2, style=QtCore.Qt.DashLine))
        self._hdg_noisy_rmse_pos = self._hdg_plot.plot(
            pen=pg.mkPen(self.NOISY_COLOR, width=2, style=QtCore.Qt.DashLine),
            name="noisy RMSE")
        self._hdg_noisy_rmse_neg = self._hdg_plot.plot(
            pen=pg.mkPen(self.NOISY_COLOR, width=2, style=QtCore.Qt.DashLine))

    def _update(self):
        if not rclpy.ok():
            QtWidgets.QApplication.quit()
            return

        gx, gy, g_yaw, g_ok = self.node.gt.get()
        nx, ny, n_yaw, n_ok = self.node.wheel_odom.get()
        lx, ly, l_yaw, l_ok = self.node.local.get()
        rx, ry, r_yaw, r_ok = self.node.noisy_odom.get()

        if not g_ok:
            return

        now = time.monotonic()

        pos_odom  = math.sqrt((gx - nx)**2 + (gy - ny)**2) if n_ok else None
        hdg_odom  = math.degrees(wrap_angle(g_yaw - n_yaw))  if n_ok else None
        pos_ekf   = math.sqrt((gx - lx)**2 + (gy - ly)**2) if l_ok else None
        hdg_ekf   = math.degrees(wrap_angle(g_yaw - l_yaw))  if l_ok else None
        pos_noisy = math.sqrt((gx - rx)**2 + (gy - ry)**2) if r_ok else None
        hdg_noisy = math.degrees(wrap_angle(g_yaw - r_yaw))  if r_ok else None

        self._buf.append((now, pos_odom, hdg_odom, pos_ekf, hdg_ekf, pos_noisy, hdg_noisy))

        # Drop samples older than the rolling window
        cutoff = now - WINDOW_SECS
        while self._buf and self._buf[0][0] < cutoff:
            self._buf.popleft()

        if not self._buf:
            return

        # Relative time — leftmost sample is t=0, window slides to the right
        t0 = self._buf[0][0]

        # Split buffer into per-source time + value lists (skip None entries)
        ts_odom,  v_pos_odom,  v_hdg_odom  = [], [], []
        ts_ekf,   v_pos_ekf,   v_hdg_ekf   = [], [], []
        ts_noisy, v_pos_noisy, v_hdg_noisy = [], [], []
        for t, po, ho, pe, he, pn, hn in self._buf:
            rel = t - t0
            if po is not None:
                ts_odom.append(rel);  v_pos_odom.append(po);  v_hdg_odom.append(ho)
            if pe is not None:
                ts_ekf.append(rel);   v_pos_ekf.append(pe);   v_hdg_ekf.append(he)
            if pn is not None:
                ts_noisy.append(rel); v_pos_noisy.append(pn); v_hdg_noisy.append(hn)

        r_pos_odom  = rmse(v_pos_odom)
        r_hdg_odom  = rmse(v_hdg_odom)
        r_pos_ekf   = rmse(v_pos_ekf)
        r_hdg_ekf   = rmse(v_hdg_ekf)
        r_pos_noisy = rmse(v_pos_noisy)
        r_hdg_noisy = rmse(v_hdg_noisy)

        # ── position plot ─────────────────────────────────────────────────
        if ts_odom:
            self._pos_odom.setData(ts_odom, v_pos_odom)
            self._pos_odom_rmse.setData(
                [ts_odom[0], ts_odom[-1]], [r_pos_odom, r_pos_odom])
        if ts_ekf:
            self._pos_ekf.setData(ts_ekf, v_pos_ekf)
            self._pos_ekf_rmse.setData(
                [ts_ekf[0], ts_ekf[-1]], [r_pos_ekf, r_pos_ekf])
        if ts_noisy:
            self._pos_noisy.setData(ts_noisy, v_pos_noisy)
            self._pos_noisy_rmse.setData(
                [ts_noisy[0], ts_noisy[-1]], [r_pos_noisy, r_pos_noisy])

        max_pos = max(
            max(v_pos_odom,  default=0.0),
            max(v_pos_ekf,   default=0.0),
            max(v_pos_noisy, default=0.0),
            r_pos_odom, r_pos_ekf, r_pos_noisy, 0.05
        )
        self._pos_plot.setXRange(0, WINDOW_SECS)
        self._pos_plot.setYRange(0, max_pos * 1.15)
        self._pos_plot.setTitle(
            f"Position error  |  "
            f"odom: {r_pos_odom:.4f} m   "
            f"noisy: {r_pos_noisy:.4f} m   "
            f"EKF: {r_pos_ekf:.4f} m"
        )

        # ── heading plot ──────────────────────────────────────────────────
        if ts_odom:
            self._hdg_odom.setData(ts_odom, v_hdg_odom)
            self._hdg_odom_rmse_pos.setData(
                [ts_odom[0], ts_odom[-1]], [ r_hdg_odom,  r_hdg_odom])
            self._hdg_odom_rmse_neg.setData(
                [ts_odom[0], ts_odom[-1]], [-r_hdg_odom, -r_hdg_odom])
        if ts_ekf:
            self._hdg_ekf.setData(ts_ekf, v_hdg_ekf)
            self._hdg_ekf_rmse_pos.setData(
                [ts_ekf[0], ts_ekf[-1]], [ r_hdg_ekf,  r_hdg_ekf])
            self._hdg_ekf_rmse_neg.setData(
                [ts_ekf[0], ts_ekf[-1]], [-r_hdg_ekf, -r_hdg_ekf])
        if ts_noisy:
            self._hdg_noisy.setData(ts_noisy, v_hdg_noisy)
            self._hdg_noisy_rmse_pos.setData(
                [ts_noisy[0], ts_noisy[-1]], [ r_hdg_noisy,  r_hdg_noisy])
            self._hdg_noisy_rmse_neg.setData(
                [ts_noisy[0], ts_noisy[-1]], [-r_hdg_noisy, -r_hdg_noisy])

        max_hdg = max(
            max((abs(e) for e in v_hdg_odom),  default=0.0),
            max((abs(e) for e in v_hdg_ekf),   default=0.0),
            max((abs(e) for e in v_hdg_noisy), default=0.0),
            r_hdg_odom, r_hdg_ekf, r_hdg_noisy, 5.0
        )
        self._hdg_plot.setXRange(0, WINDOW_SECS)
        self._hdg_plot.setYRange(-max_hdg * 1.15, max_hdg * 1.15)
        self._hdg_plot.setTitle(
            f"Heading error  |  "
            f"odom: {r_hdg_odom:.2f} °   "
            f"noisy: {r_hdg_noisy:.2f} °   "
            f"EKF: {r_hdg_ekf:.2f} °"
        )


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
