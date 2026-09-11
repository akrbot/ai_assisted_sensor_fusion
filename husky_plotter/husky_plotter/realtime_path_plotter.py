#!/usr/bin/env python3
"""Real-time XY position plot for Husky.

Live top-down view of robot position from a selectable set of sources. Ground
truth (Gazebo) is always drawn; every other source can be switched on or off
via the ``sources`` parameter, so you can isolate one signal and compare it
against ground truth (e.g. just the GPS odometry while debugging frame
alignment).

Available source keys (use these in ``sources``):
  gt              Gazebo ground truth        /gazebo/model_states   (always on)
  wheel_clean     Wheel odometry clean       /wheel/odom
  wheel_noisy     Wheel odometry noisy       /wheel/odom_noisy
  gps_clean       GPS odometry clean         /odometry/gps_clean
  gps_noisy       GPS odometry noisy         /odometry/gps_noisy
  ekf_lclean      EKF local clean            /odometry/ekf_clean
  ekf_lnoisy      EKF local noisy            /odometry/ekf_noisy
  ekf_gclean      EKF global clean           /odometry/ekf_global_clean
  ekf_gnoisy      EKF global noisy           /odometry/ekf_global_noisy
  ekf_lcustom     EKF local (custom)         /odometry/ekf_local
  ekf_gcustom     EKF global (custom)        /odometry/ekf_global

Params:
  ~robot_name   (default: husky)
  ~sources      (default: ['all'])  list of keys to plot, or ['all'].
                e.g. ['gps_clean'] to compare GPS odom against ground truth.
                Use ['none'] to plot ground truth only — a literal empty
                list ([]) can't be used here: ROS 2 params-file YAML can't
                type an empty array, so it fails to override the default
                and raises ParameterUninitializedException at startup.
  ~size         (default: 20.0)  plot side length in metres
  ~rate         (default: 30.0)  refresh rate in Hz
  ~<key>_topic  per-source topic override (e.g. ~gps_clean_topic)
  ~<key>_label  per-source legend name override (e.g. ~ekf_gnoisy_label:
                'output1'); defaults to the built-in label, and an empty
                string also falls back to it.
"""

import threading
from dataclasses import dataclass, field

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from gazebo_msgs.msg import ModelStates

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets


@dataclass
class SourceSpec:
    """Static description of one plottable position source."""
    key: str
    label: str
    topic: str
    color: tuple
    style: object          # Qt pen style for the path line
    symbol: str            # marker for the current-position dot
    width: int = 2
    symbol_size: int = 10


# Registry of every source the plotter knows about. ``gt`` is special-cased
# (ModelStates, always drawn); the rest are nav_msgs/Odometry and selectable.
_SOLID  = QtCore.Qt.SolidLine
_DOT    = QtCore.Qt.DotLine
_DASH   = QtCore.Qt.DashLine
_DASHD  = QtCore.Qt.DashDotLine

SOURCES = [
    SourceSpec('gt',          'ground truth',        '/gazebo/model_states',
               ( 70, 140, 235), _SOLID, 'o', width=2, symbol_size=12),
    SourceSpec('wheel_clean', 'wheel odom (clean)',  '/wheel/odom',
               (235, 130,  40), _DOT,   'o', width=1, symbol_size=8),
    SourceSpec('wheel_noisy', 'wheel odom (noisy)',  '/wheel/odom_noisy',
               (220,  60,  60), _DOT,   'o', width=1, symbol_size=8),
    SourceSpec('gps_clean',   'GPS odom (clean)',    '/odometry/gps_clean',
               (240, 160,  30), _DASH,  '+', width=2, symbol_size=12),
    SourceSpec('gps_noisy',   'GPS odom (noisy)',    '/odometry/gps_noisy',
               (200,  80,  80), _DASH,  'x', width=2, symbol_size=12),
    SourceSpec('ekf_lclean',  'EKF local clean',     '/odometry/ekf_clean',
               ( 50, 200,  90), _DASH,  's'),
    SourceSpec('ekf_lnoisy',  'EKF local noisy',     '/odometry/ekf_noisy',
               (210,  50, 200), _DASH,  's'),
    SourceSpec('ekf_gclean',  'EKF global clean',    '/odometry/ekf_global_clean',
               ( 30, 200, 210), _DASH,  't'),
    SourceSpec('ekf_gnoisy',  'EKF global noisy',    '/odometry/ekf_global_noisy',
               (150,  80, 220), _DASH,  't'),
    SourceSpec('ekf_lcustom', 'EKF local (custom)',  '/odometry/ekf_local',
               (235, 220,  40), _DASHD, 'd'),
    SourceSpec('ekf_gcustom', 'EKF global (custom)', '/odometry/ekf_global',
               (245, 245, 245), _DASHD, 'd'),
]
SOURCES_BY_KEY = {s.key: s for s in SOURCES}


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

        self.declare_parameter('robot_name', 'husky')
        self.declare_parameter('sources', ['all'])
        self.declare_parameter('size', 20.0)
        self.declare_parameter('rate', 30.0)
        for spec in SOURCES:
            self.declare_parameter(f'{spec.key}_topic', spec.topic)
            self.declare_parameter(f'{spec.key}_label', spec.label)

        self.robot_name = self.get_parameter('robot_name').value
        requested = list(self.get_parameter('sources').value)

        # Resolve which sources to draw. Ground truth is always included.
        if 'all' in requested:
            enabled = [s.key for s in SOURCES]
        elif requested == ['none']:
            # Sentinel for "ground truth only" — a literal empty list can't
            # be expressed in a ROS 2 params-file YAML (untyped [] breaks
            # declare_parameter), so 'none' stands in for it here.
            enabled = []
        else:
            unknown = [k for k in requested if k not in SOURCES_BY_KEY]
            if unknown:
                self.get_logger().warn(
                    f"unknown source keys ignored: {unknown}; "
                    f"valid keys: {list(SOURCES_BY_KEY)}")
            enabled = [k for k in requested if k in SOURCES_BY_KEY]
        if 'gt' not in enabled:
            enabled.insert(0, 'gt')
        # Preserve registry order for stable colours/legend.
        self.enabled = [s.key for s in SOURCES if s.key in enabled]

        # One LatestPose + subscription per enabled source.
        self.poses = {}
        self.labels = {}
        for key in self.enabled:
            spec = SOURCES_BY_KEY[key]
            topic = self.get_parameter(f'{key}_topic').value
            # Legend name; blank in the YAML falls back to the built-in label.
            self.labels[key] = (
                str(self.get_parameter(f'{key}_label').value).strip()
                or spec.label)
            pose = LatestPose()
            self.poses[key] = pose
            if key == 'gt':
                self.create_subscription(
                    ModelStates, topic, self._gt_callback, 10)
            else:
                self.create_subscription(
                    Odometry, topic, pose.odom_callback, 10)

        self.get_logger().info(
            "realtime_path_plotter plotting: "
            + ", ".join(f"{k}='{self.get_parameter(k + '_topic').value}'"
                        for k in self.enabled))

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
        self.poses['gt'].set_xy(p.x, p.y)


class PathPlotWindow(QtWidgets.QMainWindow):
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
        self.setWindowTitle(
            "Husky localisation — XY paths vs ground truth  (press C to clear trail)")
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

        # Build path line + current-position dot + history buffers per source.
        self.paths = {}
        self.dots = {}
        self.hist = {}
        for key in self.node.enabled:
            spec = SOURCES_BY_KEY[key]
            self.paths[key] = p.plot(
                pen=pg.mkPen(spec.color, width=spec.width, style=spec.style),
                name=self.node.labels[key])
            self.dots[key] = p.plot(
                pen=None, symbol=spec.symbol, symbolSize=spec.symbol_size,
                symbolBrush=spec.color, symbolPen=None)
            self.hist[key] = ([], [])

    def _update(self):
        if not rclpy.ok():
            QtWidgets.QApplication.quit()
            return

        for key in self.node.enabled:
            x, y, ok = self.node.poses[key].get()
            if not ok:
                continue
            xs, ys = self.hist[key]
            # Skip exact repeats (source at rest between ticks). PyQtGraph
            # renders a degenerate zero-length segment as a spurious line
            # spanning the full plot width instead of nothing, so appending
            # every stationary tick corrupts the whole trail with fake bars.
            if not xs or x != xs[-1] or y != ys[-1]:
                xs.append(x); ys.append(y)
                self.paths[key].setData(xs, ys)
            self.dots[key].setData([x], [y])

    def keyPressEvent(self, event):
        # 'C' wipes the drawn trail for every source without restarting the
        # node — handy for dropping an uninteresting lead-in (e.g. a long
        # straight run before the maneuver you actually want to look at).
        if event.key() == QtCore.Qt.Key_C:
            for key in self.node.enabled:
                self.hist[key] = ([], [])
                self.paths[key].setData([], [])
            self.node.get_logger().info('path trail cleared')
        else:
            super().keyPressEvent(event)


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
