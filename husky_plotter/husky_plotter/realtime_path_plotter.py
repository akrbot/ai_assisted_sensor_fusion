#!/usr/bin/env python3
"""Real-time XY position plot for Husky.

Live top-down view of robot position from six sources:
  - Gazebo ground truth  (/gazebo/model_states)   blue
  - Wheel odometry       (/wheel/odom)             orange  (dotted)
  - Local EKF            (/odometry/local)         green   (dashed)
  - Noisy wheel odom     (/wheel/odom_noisy)       red     (dotted)
  - IMU dead reckoning   (/imu/odom_clean)         purple  (dashed)
  - IMU dead reckoning   (/imu/odom_noisy)         magenta (dotted)

Params:
  ~robot_name               (default: husky)
  ~gt_topic                 (default: /gazebo/model_states)
  ~wheel_odom_topic         (default: /wheel/odom)
  ~local_topic              (default: /odometry/local)
  ~noisy_odom_topic         (default: /wheel/odom_noisy)
  ~imu_odom_clean_topic     (default: /imu/odom_clean)
  ~imu_odom_noisy_topic     (default: /imu/odom_noisy)
  ~size                     (default: 20.0)   plot side length in metres
  ~rate                     (default: 30.0)   refresh rate in Hz
"""

import threading

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from gazebo_msgs.msg import ModelStates

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets


class LatestPose:
    """Thread-safe holder for the latest x, y of one source."""

    def __init__(self):
        self.lock = threading.Lock()
        self.have_data = False
        self.x = 0.0
        self.y = 0.0

    def odom_callback(self, msg):
        with self.lock:
            self.x = msg.pose.pose.position.x
            self.y = msg.pose.pose.position.y
            self.have_data = True

    def set_xy(self, x, y):
        with self.lock:
            self.x = x
            self.y = y
            self.have_data = True

    def get(self):
        with self.lock:
            return (self.x, self.y, self.have_data)


class RealtimePathPlotter(Node):
    def __init__(self):
        super().__init__('realtime_path_plotter')

        self.declare_parameter('robot_name',            'husky')
        self.declare_parameter('gt_topic',              '/gazebo/model_states')
        self.declare_parameter('wheel_odom_topic',      '/wheel/odom')
        self.declare_parameter('local_topic',           '/odometry/local')
        self.declare_parameter('noisy_odom_topic',      '/wheel/odom_noisy')
        self.declare_parameter('imu_odom_clean_topic',  '/imu/odom_clean')
        self.declare_parameter('imu_odom_noisy_topic',  '/imu/odom_noisy')
        self.declare_parameter('size', 20.0)
        self.declare_parameter('rate', 30.0)

        self.robot_name         = self.get_parameter('robot_name').value
        gt_topic                = self.get_parameter('gt_topic').value
        wheel_odom_topic        = self.get_parameter('wheel_odom_topic').value
        local_topic             = self.get_parameter('local_topic').value
        noisy_odom_topic        = self.get_parameter('noisy_odom_topic').value
        imu_odom_clean_topic    = self.get_parameter('imu_odom_clean_topic').value
        imu_odom_noisy_topic    = self.get_parameter('imu_odom_noisy_topic').value

        self.gt             = LatestPose()
        self.wheel_odom     = LatestPose()
        self.local          = LatestPose()
        self.noisy_odom     = LatestPose()
        self.imu_odom_clean = LatestPose()
        self.imu_odom_noisy = LatestPose()

        self.create_subscription(ModelStates, gt_topic,             self._gt_callback,                  10)
        self.create_subscription(Odometry,    wheel_odom_topic,     self.wheel_odom.odom_callback,      10)
        self.create_subscription(Odometry,    local_topic,          self.local.odom_callback,           10)
        self.create_subscription(Odometry,    noisy_odom_topic,     self.noisy_odom.odom_callback,      10)
        self.create_subscription(Odometry,    imu_odom_clean_topic, self.imu_odom_clean.odom_callback,  10)
        self.create_subscription(Odometry,    imu_odom_noisy_topic, self.imu_odom_noisy.odom_callback,  10)

        self.get_logger().info(
            f"realtime_path_plotter: GT='{gt_topic}' (model '{self.robot_name}'), "
            f"wheel='{wheel_odom_topic}', local='{local_topic}', "
            f"noisy_wheel='{noisy_odom_topic}', "
            f"imu_clean='{imu_odom_clean_topic}', imu_noisy='{imu_odom_noisy_topic}'"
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
        self.gt.set_xy(p.x, p.y)


class PathPlotWindow(QtWidgets.QMainWindow):
    GT_COLOR             = ( 70, 140, 235)   # blue
    WHEEL_ODOM_COLOR     = (235, 130,  40)   # orange
    LOCAL_COLOR          = ( 50, 200,  90)   # green
    NOISY_ODOM_COLOR     = (220,  60,  60)   # red
    IMU_CLEAN_COLOR      = (150,  60, 210)   # purple
    IMU_NOISY_COLOR      = (220,  50, 180)   # magenta

    def __init__(self, node):
        super().__init__()
        self.node = node
        self.half = float(node.get_parameter('size').value) / 2.0
        self.rate = float(node.get_parameter('rate').value)

        self._build_ui()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self._update)
        self.timer.start(int(1000.0 / self.rate))

    def _build_ui(self):
        pg.setConfigOptions(antialias=True)
        self.setWindowTitle("Husky localization — XY path (purple/magenta = IMU dead reckoning)")
        self.resize(900, 900)

        widget = pg.GraphicsLayoutWidget()
        self.setCentralWidget(widget)

        p = widget.addPlot(title="Robot position (X-Y)")
        p.setLabel("bottom", "x", units="m")
        p.setLabel("left",   "y", units="m")
        p.showGrid(x=True, y=True, alpha=0.3)
        p.addLegend(offset=(10, 10))
        p.setAspectLocked(True)
        p.setXRange(-self.half, self.half)
        p.setYRange(-self.half, self.half)
        p.disableAutoRange()
        p.addLine(x=0, pen=pg.mkPen((120, 120, 120), width=1))
        p.addLine(y=0, pen=pg.mkPen((120, 120, 120), width=1))

        # ── Trailing path lines ──────────────────────────────────────────────
        self.path_gt = p.plot(
            pen=pg.mkPen(self.GT_COLOR, width=2),
            name="ground truth")
        self.path_wheel_odom = p.plot(
            pen=pg.mkPen(self.WHEEL_ODOM_COLOR, width=1,
                         style=QtCore.Qt.DotLine),
            name="wheel odom (clean)")
        self.path_local = p.plot(
            pen=pg.mkPen(self.LOCAL_COLOR, width=2,
                         style=QtCore.Qt.DashLine),
            name="EKF local")
        self.path_noisy_odom = p.plot(
            pen=pg.mkPen(self.NOISY_ODOM_COLOR, width=1,
                         style=QtCore.Qt.DotLine),
            name="wheel odom (noisy)")
        self.path_imu_clean = p.plot(
            pen=pg.mkPen(self.IMU_CLEAN_COLOR, width=1,
                         style=QtCore.Qt.DashLine),
            name="IMU dead reckoning (clean)")
        self.path_imu_noisy = p.plot(
            pen=pg.mkPen(self.IMU_NOISY_COLOR, width=1,
                         style=QtCore.Qt.DotLine),
            name="IMU dead reckoning (noisy)")

        # ── Current-position dots ────────────────────────────────────────────
        self.dot_gt = p.plot(
            pen=None, symbol="o", symbolSize=12,
            symbolBrush=self.GT_COLOR, symbolPen=None)
        self.dot_wheel_odom = p.plot(
            pen=None, symbol="o", symbolSize=10,
            symbolBrush=self.WHEEL_ODOM_COLOR, symbolPen=None)
        self.dot_local = p.plot(
            pen=None, symbol="o", symbolSize=10,
            symbolBrush=self.LOCAL_COLOR, symbolPen=None)
        self.dot_noisy_odom = p.plot(
            pen=None, symbol="o", symbolSize=10,
            symbolBrush=self.NOISY_ODOM_COLOR, symbolPen=None)
        self.dot_imu_clean = p.plot(
            pen=None, symbol="t", symbolSize=10,
            symbolBrush=self.IMU_CLEAN_COLOR, symbolPen=None)
        self.dot_imu_noisy = p.plot(
            pen=None, symbol="t", symbolSize=10,
            symbolBrush=self.IMU_NOISY_COLOR, symbolPen=None)

        # ── Path history buffers ─────────────────────────────────────────────
        self.gt_x,          self.gt_y          = [], []
        self.wheel_odom_x,  self.wheel_odom_y  = [], []
        self.local_x,       self.local_y       = [], []
        self.noisy_odom_x,  self.noisy_odom_y  = [], []
        self.imu_clean_x,   self.imu_clean_y   = [], []
        self.imu_noisy_x,   self.imu_noisy_y   = [], []

    def _update(self):
        if not rclpy.ok():
            QtWidgets.QApplication.quit()
            return

        gx, gy, g_ok   = self.node.gt.get()
        nx, ny, n_ok   = self.node.wheel_odom.get()
        lx, ly, l_ok   = self.node.local.get()
        rx, ry, r_ok   = self.node.noisy_odom.get()
        icx, icy, ic_ok = self.node.imu_odom_clean.get()
        inx, iny, in_ok = self.node.imu_odom_noisy.get()

        if g_ok:
            self.gt_x.append(gx); self.gt_y.append(gy)
            self.path_gt.setData(self.gt_x, self.gt_y)
            self.dot_gt.setData([gx], [gy])

        if n_ok:
            self.wheel_odom_x.append(nx); self.wheel_odom_y.append(ny)
            self.path_wheel_odom.setData(self.wheel_odom_x, self.wheel_odom_y)
            self.dot_wheel_odom.setData([nx], [ny])

        if l_ok:
            self.local_x.append(lx); self.local_y.append(ly)
            self.path_local.setData(self.local_x, self.local_y)
            self.dot_local.setData([lx], [ly])

        if r_ok:
            self.noisy_odom_x.append(rx); self.noisy_odom_y.append(ry)
            self.path_noisy_odom.setData(self.noisy_odom_x, self.noisy_odom_y)
            self.dot_noisy_odom.setData([rx], [ry])

        if ic_ok:
            self.imu_clean_x.append(icx); self.imu_clean_y.append(icy)
            self.path_imu_clean.setData(self.imu_clean_x, self.imu_clean_y)
            self.dot_imu_clean.setData([icx], [icy])

        if in_ok:
            self.imu_noisy_x.append(inx); self.imu_noisy_y.append(iny)
            self.path_imu_noisy.setData(self.imu_noisy_x, self.imu_noisy_y)
            self.dot_imu_noisy.setData([inx], [iny])


def main(args=None):
    rclpy.init(args=args)
    node = RealtimePathPlotter()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    app = QtWidgets.QApplication([])
    win = PathPlotWindow(node)
    win.show()
    try:
        app.exec_()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
