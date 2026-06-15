#!/usr/bin/env python3
"""Real-time XY position plot for Husky.

Live top-down view of robot position from seven sources:
  - Gazebo ground truth      (/gazebo/model_states)        blue    (solid)
  - Wheel odometry clean     (/wheel/odom)                 orange  (dotted)
  - Wheel odometry noisy     (/wheel/odom_noisy)           red     (dotted)
  - EKF local clean          (/odometry/ekf_clean)         green   (dashed)
  - EKF local noisy          (/odometry/ekf_noisy)         magenta (dashed)
  - EKF global clean         (/odometry/ekf_global_clean)  cyan    (dashed)
  - EKF global noisy         (/odometry/ekf_global_noisy)  purple  (dashed)

Params:
  ~robot_name               (default: husky)
  ~gt_topic                 (default: /gazebo/model_states)
  ~wheel_odom_topic         (default: /wheel/odom)
  ~noisy_odom_topic         (default: /wheel/odom_noisy)
  ~ekf_clean_topic          (default: /odometry/ekf_clean)
  ~ekf_noisy_topic          (default: /odometry/ekf_noisy)
  ~ekf_global_clean_topic   (default: /odometry/ekf_global_clean)
  ~ekf_global_noisy_topic   (default: /odometry/ekf_global_noisy)
  ~size                     (default: 20.0)  plot side length in metres
  ~rate                     (default: 30.0)  refresh rate in Hz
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

        self.declare_parameter('robot_name',         'husky')
        self.declare_parameter('gt_topic',           '/gazebo/model_states')
        self.declare_parameter('wheel_odom_topic',   '/wheel/odom')
        self.declare_parameter('noisy_odom_topic',   '/wheel/odom_noisy')
        self.declare_parameter('ekf_clean_topic',    '/odometry/ekf_clean')
        self.declare_parameter('ekf_noisy_topic',    '/odometry/ekf_noisy')
        self.declare_parameter('ekf_global_clean_topic', '/odometry/ekf_global_clean')
        self.declare_parameter('ekf_global_noisy_topic', '/odometry/ekf_global_noisy')
        self.declare_parameter('ekf_local_custom_topic',  '/odometry/ekf_local')
        self.declare_parameter('ekf_global_custom_topic', '/odometry/ekf_global')
        self.declare_parameter('size', 20.0)
        self.declare_parameter('rate', 30.0)

        self.robot_name      = self.get_parameter('robot_name').value
        gt_topic             = self.get_parameter('gt_topic').value
        wheel_odom_topic     = self.get_parameter('wheel_odom_topic').value
        noisy_odom_topic     = self.get_parameter('noisy_odom_topic').value
        ekf_clean_topic      = self.get_parameter('ekf_clean_topic').value
        ekf_noisy_topic      = self.get_parameter('ekf_noisy_topic').value
        ekf_global_clean_topic = self.get_parameter('ekf_global_clean_topic').value
        ekf_global_noisy_topic = self.get_parameter('ekf_global_noisy_topic').value
        ekf_local_custom_topic  = self.get_parameter('ekf_local_custom_topic').value
        ekf_global_custom_topic = self.get_parameter('ekf_global_custom_topic').value

        self.gt           = LatestPose()
        self.wheel_odom   = LatestPose()
        self.noisy_odom   = LatestPose()
        self.ekf_clean    = LatestPose()
        self.ekf_noisy    = LatestPose()
        self.ekf_g_clean  = LatestPose()
        self.ekf_g_noisy  = LatestPose()
        self.ekf_l_custom = LatestPose()
        self.ekf_g_custom = LatestPose()

        self.create_subscription(ModelStates, gt_topic,          self._gt_callback,              10)
        self.create_subscription(Odometry,    wheel_odom_topic,  self.wheel_odom.odom_callback,  10)
        self.create_subscription(Odometry,    noisy_odom_topic,  self.noisy_odom.odom_callback,  10)
        self.create_subscription(Odometry,    ekf_clean_topic,   self.ekf_clean.odom_callback,   10)
        self.create_subscription(Odometry,    ekf_noisy_topic,   self.ekf_noisy.odom_callback,   10)
        self.create_subscription(Odometry,    ekf_global_clean_topic, self.ekf_g_clean.odom_callback, 10)
        self.create_subscription(Odometry,    ekf_global_noisy_topic, self.ekf_g_noisy.odom_callback, 10)
        self.create_subscription(Odometry,    ekf_local_custom_topic,  self.ekf_l_custom.odom_callback, 10)
        self.create_subscription(Odometry,    ekf_global_custom_topic, self.ekf_g_custom.odom_callback, 10)

        self.get_logger().info(
            f"realtime_path_plotter: GT='{gt_topic}' (model '{self.robot_name}'), "
            f"wheel='{wheel_odom_topic}', noisy_wheel='{noisy_odom_topic}', "
            f"ekf_clean='{ekf_clean_topic}', ekf_noisy='{ekf_noisy_topic}', "
            f"ekf_global_clean='{ekf_global_clean_topic}', "
            f"ekf_global_noisy='{ekf_global_noisy_topic}'"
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
    GT_COLOR         = ( 70, 140, 235)   # blue
    WHEEL_CLEAN_COLOR= (235, 130,  40)   # orange
    WHEEL_NOISY_COLOR= (220,  60,  60)   # red
    EKF_CLEAN_COLOR  = ( 50, 200,  90)   # green   — local clean
    EKF_NOISY_COLOR  = (210,  50, 200)   # magenta — local noisy
    EKF_GCLEAN_COLOR = ( 30, 200, 210)   # cyan    — global clean
    EKF_GNOISY_COLOR = (150,  80, 220)   # purple  — global noisy
    EKF_LCUSTOM_COLOR= (235, 220,  40)   # yellow  — custom local
    EKF_GCUSTOM_COLOR= (245, 245, 245)   # white   — custom global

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
        self.setWindowTitle("Husky localisation — clean (green) vs noisy (magenta) EKF")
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

        # ── path lines ───────────────────────────────────────────────────────
        self.path_gt = p.plot(
            pen=pg.mkPen(self.GT_COLOR, width=2),
            name="ground truth")
        self.path_wheel_clean = p.plot(
            pen=pg.mkPen(self.WHEEL_CLEAN_COLOR, width=1,
                         style=QtCore.Qt.DotLine),
            name="wheel odom (clean)")
        self.path_wheel_noisy = p.plot(
            pen=pg.mkPen(self.WHEEL_NOISY_COLOR, width=1,
                         style=QtCore.Qt.DotLine),
            name="wheel odom (noisy)")
        self.path_ekf_clean = p.plot(
            pen=pg.mkPen(self.EKF_CLEAN_COLOR, width=2,
                         style=QtCore.Qt.DashLine),
            name="EKF local clean")
        self.path_ekf_noisy = p.plot(
            pen=pg.mkPen(self.EKF_NOISY_COLOR, width=2,
                         style=QtCore.Qt.DashLine),
            name="EKF local noisy")
        self.path_ekf_gclean = p.plot(
            pen=pg.mkPen(self.EKF_GCLEAN_COLOR, width=2,
                         style=QtCore.Qt.DashLine),
            name="EKF global clean")
        self.path_ekf_gnoisy = p.plot(
            pen=pg.mkPen(self.EKF_GNOISY_COLOR, width=2,
                         style=QtCore.Qt.DashLine),
            name="EKF global noisy")
        self.path_ekf_lcustom = p.plot(
            pen=pg.mkPen(self.EKF_LCUSTOM_COLOR, width=2,
                         style=QtCore.Qt.DashDotLine),
            name="EKF local (custom)")
        self.path_ekf_gcustom = p.plot(
            pen=pg.mkPen(self.EKF_GCUSTOM_COLOR, width=2,
                         style=QtCore.Qt.DashDotLine),
            name="EKF global (custom)")

        # ── current-position dots ─────────────────────────────────────────────
        self.dot_gt = p.plot(
            pen=None, symbol="o", symbolSize=12,
            symbolBrush=self.GT_COLOR, symbolPen=None)
        self.dot_wheel_clean = p.plot(
            pen=None, symbol="o", symbolSize=8,
            symbolBrush=self.WHEEL_CLEAN_COLOR, symbolPen=None)
        self.dot_wheel_noisy = p.plot(
            pen=None, symbol="o", symbolSize=8,
            symbolBrush=self.WHEEL_NOISY_COLOR, symbolPen=None)
        self.dot_ekf_clean = p.plot(
            pen=None, symbol="s", symbolSize=10,
            symbolBrush=self.EKF_CLEAN_COLOR, symbolPen=None)
        self.dot_ekf_noisy = p.plot(
            pen=None, symbol="s", symbolSize=10,
            symbolBrush=self.EKF_NOISY_COLOR, symbolPen=None)
        self.dot_ekf_gclean = p.plot(
            pen=None, symbol="t", symbolSize=10,
            symbolBrush=self.EKF_GCLEAN_COLOR, symbolPen=None)
        self.dot_ekf_gnoisy = p.plot(
            pen=None, symbol="t", symbolSize=10,
            symbolBrush=self.EKF_GNOISY_COLOR, symbolPen=None)
        self.dot_ekf_lcustom = p.plot(
            pen=None, symbol="d", symbolSize=10,
            symbolBrush=self.EKF_LCUSTOM_COLOR, symbolPen=None)
        self.dot_ekf_gcustom = p.plot(
            pen=None, symbol="d", symbolSize=10,
            symbolBrush=self.EKF_GCUSTOM_COLOR, symbolPen=None)

        # ── history buffers ───────────────────────────────────────────────────
        self.gt_x,           self.gt_y           = [], []
        self.wheel_clean_x,  self.wheel_clean_y  = [], []
        self.wheel_noisy_x,  self.wheel_noisy_y  = [], []
        self.ekf_clean_x,    self.ekf_clean_y    = [], []
        self.ekf_noisy_x,    self.ekf_noisy_y    = [], []
        self.ekf_gclean_x,   self.ekf_gclean_y   = [], []
        self.ekf_gnoisy_x,   self.ekf_gnoisy_y   = [], []
        self.ekf_lcustom_x,  self.ekf_lcustom_y  = [], []
        self.ekf_gcustom_x,  self.ekf_gcustom_y  = [], []

    def _update(self):
        if not rclpy.ok():
            QtWidgets.QApplication.quit()
            return

        gx,  gy,  g_ok  = self.node.gt.get()
        wcx, wcy, wc_ok = self.node.wheel_odom.get()
        wnx, wny, wn_ok = self.node.noisy_odom.get()
        ecx, ecy, ec_ok = self.node.ekf_clean.get()
        enx, eny, en_ok = self.node.ekf_noisy.get()
        gcx, gcy, gc_ok = self.node.ekf_g_clean.get()
        gnx, gny, gn_ok = self.node.ekf_g_noisy.get()
        lcx, lcy, lcu_ok = self.node.ekf_l_custom.get()
        gcux, gcuy, gcu_ok = self.node.ekf_g_custom.get()

        if g_ok:
            self.gt_x.append(gx); self.gt_y.append(gy)
            self.path_gt.setData(self.gt_x, self.gt_y)
            self.dot_gt.setData([gx], [gy])

        if wc_ok:
            self.wheel_clean_x.append(wcx); self.wheel_clean_y.append(wcy)
            self.path_wheel_clean.setData(self.wheel_clean_x, self.wheel_clean_y)
            self.dot_wheel_clean.setData([wcx], [wcy])

        if wn_ok:
            self.wheel_noisy_x.append(wnx); self.wheel_noisy_y.append(wny)
            self.path_wheel_noisy.setData(self.wheel_noisy_x, self.wheel_noisy_y)
            self.dot_wheel_noisy.setData([wnx], [wny])

        if ec_ok:
            self.ekf_clean_x.append(ecx); self.ekf_clean_y.append(ecy)
            self.path_ekf_clean.setData(self.ekf_clean_x, self.ekf_clean_y)
            self.dot_ekf_clean.setData([ecx], [ecy])

        if en_ok:
            self.ekf_noisy_x.append(enx); self.ekf_noisy_y.append(eny)
            self.path_ekf_noisy.setData(self.ekf_noisy_x, self.ekf_noisy_y)
            self.dot_ekf_noisy.setData([enx], [eny])

        if gc_ok:
            self.ekf_gclean_x.append(gcx); self.ekf_gclean_y.append(gcy)
            self.path_ekf_gclean.setData(self.ekf_gclean_x, self.ekf_gclean_y)
            self.dot_ekf_gclean.setData([gcx], [gcy])

        if gn_ok:
            self.ekf_gnoisy_x.append(gnx); self.ekf_gnoisy_y.append(gny)
            self.path_ekf_gnoisy.setData(self.ekf_gnoisy_x, self.ekf_gnoisy_y)
            self.dot_ekf_gnoisy.setData([gnx], [gny])

        if lcu_ok:
            self.ekf_lcustom_x.append(lcx); self.ekf_lcustom_y.append(lcy)
            self.path_ekf_lcustom.setData(self.ekf_lcustom_x, self.ekf_lcustom_y)
            self.dot_ekf_lcustom.setData([lcx], [lcy])

        if gcu_ok:
            self.ekf_gcustom_x.append(gcux); self.ekf_gcustom_y.append(gcuy)
            self.path_ekf_gcustom.setData(self.ekf_gcustom_x, self.ekf_gcustom_y)
            self.dot_ekf_gcustom.setData([gcux], [gcuy])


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
