#!/usr/bin/env python3
"""
Web dashboard for live sensor-fault injection.

Serves a small browser UI (no external web framework, no rosbridge) that reads
and writes the parameters of the three fault-injector nodes:

  /noisy_wheel_odom   (encoders)
  /imu_fault_injector (IMU)
  /gps_fault_injector (GPS)

The node talks to those injectors over the standard rcl_interfaces parameter
services (get_parameters / set_parameters), so it works with any running
injector without code changes. An HTTP server runs in a background thread and
exchanges JSON with the page:

  GET  /api/schema  → static description of every control (rendered by the page)
  GET  /api/state   → per-node online flag + current value / active / disabled
                      for every parameter
  POST /api/set     → {node, name, value}      set one parameter
  POST /api/reset   → {node?}                   restore clean defaults

All ROS work happens on the executor thread (timers); HTTP handler threads only
touch shared state under a lock or hand work to the executor via a queue.

  ros2 launch husky_sensor_sim fault_web.launch.py
  # then open http://localhost:8080
"""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from ament_index_python.packages import get_package_share_directory
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.node import Node
from std_msgs.msg import String


# ── control schema ────────────────────────────────────────────────────────────
# Each parameter is described once here; the page renders from /api/schema and
# the node computes active/disabled state from the same metadata.
#
# kind:       'enum' | 'bool' | 'float'
# clean:      value that counts as "no fault"
# fault:      how to decide the knob is an ACTIVE fault
#               'not_none' | 'is_false' | 'is_true' | 'nonzero' | 'not_one'
#               None  → modifier only (never counted as an active fault)
# continuous: True for distortions that a hard failure_mode / disable overrides
# role:       'enable' | 'mode' | 'intermittent' for the special scope drivers

_BOOL, _FLOAT, _ENUM = 'bool', 'float', 'enum'

ENC_WHEELS = ('front_left', 'front_right', 'rear_left', 'rear_right')
IMU_AXES = ('gyro_x', 'gyro_y', 'gyro_z', 'accel_x', 'accel_y', 'accel_z')
IMU_SENSORS = ('gyro', 'accel')
GPS_AXES = ('latitude', 'longitude', 'altitude')


def _p(name, label, kind, clean, fault=None, continuous=False,
       role=None, options=None, vmin=None, vmax=None, step=None):
    # vmin/vmax/step: when given on a float param, the page renders a slider
    # (committing on mouse release) instead of a free number box.
    return {'name': name, 'label': label, 'kind': kind, 'clean': clean,
            'fault': fault, 'continuous': continuous, 'role': role,
            'options': options, 'min': vmin, 'max': vmax, 'step': step}


def _encoder_section(wheel):
    return {
        'title': wheel, 'scope': wheel,
        'params': [
            _p(f'{wheel}.failure_mode', 'failure_mode', _ENUM, 'none',
               fault='not_none', role='mode',
               options=['none', 'dropout', 'stuck']),
            _p(f'{wheel}.enabled', 'enabled', _BOOL, True,
               fault='is_false', role='enable'),
            # Wheel angular velocity is typically a few rad/s; these ranges go
            # from healthy noise up to clearly faulty without losing resolution.
            _p(f'{wheel}.noise_sigma', 'noise σ (rad/s)', _FLOAT, 0.0,
               fault='nonzero', continuous=True, vmin=0.0, vmax=2.0, step=0.02),
            _p(f'{wheel}.bias', 'bias (rad/s)', _FLOAT, 0.0,
               fault='nonzero', continuous=True, vmin=-2.0, vmax=2.0, step=0.02),
            _p(f'{wheel}.scale', 'scale', _FLOAT, 1.0,
               fault='not_one', continuous=True, vmin=0.8, vmax=1.2, step=0.005),
            _p(f'{wheel}.spike_enabled', 'spike', _BOOL, False,
               fault='is_true', continuous=True),
            _p(f'{wheel}.spike_magnitude', 'spike mag (rad/s)', _FLOAT, 5.0,
               continuous=True, vmin=0.0, vmax=20.0, step=0.2),
            _p(f'{wheel}.spike_probability', 'spike prob', _FLOAT, 0.05,
               continuous=True, vmin=0.0, vmax=1.0, step=0.01),
        ],
    }


def _imu_axis_section(axis):
    # Realistic degraded ranges for a MEMS IMU (gyro in rad/s, accel in m/s²).
    # Healthy noise is tiny (Gazebo gyro σ≈1e-3, accel σ≈1e-2); the upper bounds
    # leave room to drive the axis well into "faulty" territory.
    if axis.startswith('gyro'):
        unit, noise_max, bias_lim = 'rad/s', 0.1, 0.1
    else:
        unit, noise_max, bias_lim = 'm/s²', 2.0, 2.0
    return {
        'title': axis, 'scope': 'global',
        'params': [
            _p(f'{axis}.noise_sigma', f'noise σ ({unit})', _FLOAT, 0.0,
               fault='nonzero', continuous=True,
               vmin=0.0, vmax=noise_max, step=noise_max / 100.0),
            _p(f'{axis}.bias', f'bias ({unit})', _FLOAT, 0.0,
               fault='nonzero', continuous=True,
               vmin=-bias_lim, vmax=bias_lim, step=bias_lim / 100.0),
            _p(f'{axis}.scale', 'scale', _FLOAT, 1.0,
               fault='not_one', continuous=True,
               vmin=0.9, vmax=1.1, step=0.001),
            _p(f'{axis}.drift_rate', 'drift rate', _FLOAT, 0.0,
               fault='nonzero', continuous=True),
            _p(f'{axis}.dead', 'dead', _BOOL, False,
               fault='is_true', continuous=True),
        ],
    }


def _imu_sensor_section(sensor):
    if sensor == 'gyro':
        unit, spike_max = 'rad/s', 10.0
    else:
        unit, spike_max = 'm/s²', 50.0
    return {
        'title': sensor, 'scope': 'global',
        'params': [
            _p(f'{sensor}.spike_enabled', 'spike', _BOOL, False,
               fault='is_true', continuous=True),
            _p(f'{sensor}.spike_magnitude', f'spike mag ({unit})', _FLOAT, None,
               continuous=True, vmin=0.0, vmax=spike_max, step=spike_max / 100.0),
            _p(f'{sensor}.spike_probability', 'spike prob', _FLOAT, 0.02,
               continuous=True, vmin=0.0, vmax=1.0, step=0.01),
            _p(f'{sensor}.saturation_enabled', 'saturation', _BOOL, False,
               fault='is_true', continuous=True),
            _p(f'{sensor}.saturation_limit', 'sat limit', _FLOAT, None,
               continuous=True),
        ],
    }


def _gps_axis_section(axis):
    return {
        'title': axis, 'scope': 'global',
        'params': [
            # GPS error budget in metres: sub-metre healthy up to tens of
            # metres under heavy degradation.
            _p(f'{axis}.noise_sigma', 'noise σ (m)', _FLOAT, 0.0,
               fault='nonzero', continuous=True, vmin=0.0, vmax=20.0, step=0.2),
            _p(f'{axis}.bias', 'bias (m)', _FLOAT, 0.0,
               fault='nonzero', continuous=True, vmin=-20.0, vmax=20.0, step=0.2),
            _p(f'{axis}.drift_rate', 'drift rate (m/s)', _FLOAT, 0.0,
               fault='nonzero', continuous=True, vmin=-2.0, vmax=2.0, step=0.02),
            _p(f'{axis}.dead', 'dead', _BOOL, False,
               fault='is_true', continuous=True),
        ],
    }


def _global_section(modes):
    """Global enable / failure_mode / intermittent_drop_prob block."""
    return {
        'title': 'global', 'scope': 'global',
        'params': [
            _p('failure_mode', 'failure_mode', _ENUM, 'none',
               fault='not_none', role='mode', options=modes),
            _p('enabled', 'enabled', _BOOL, True,
               fault='is_false', role='enable'),
            _p('intermittent_drop_prob', 'intermittent drop prob', _FLOAT, 0.0,
               fault='nonzero', role='intermittent'),
        ],
    }


SCHEMA = {
    'encoders': {
        'ros_node': '/noisy_wheel_odom',
        'title': 'Encoders',
        # Encoders have no global scope: failure_mode is per-wheel.
        'sections': [_encoder_section(w) for w in ENC_WHEELS],
    },
    'imu': {
        'ros_node': '/imu_fault_injector',
        'title': 'IMU',
        'sections': (
            [_global_section(['none', 'dropout', 'stuck', 'intermittent'])]
            + [_imu_axis_section(a) for a in IMU_AXES]
            + [_imu_sensor_section(s) for s in IMU_SENSORS]
        ),
    },
    'gps': {
        'ros_node': '/gps_fault_injector',
        'title': 'GPS',
        'sections': (
            [_global_section(['none', 'dropout', 'stuck', 'intermittent'])]
            + [_gps_axis_section(a) for a in GPS_AXES]
            + [{'title': 'horizontal', 'scope': 'global', 'params': [
                _p('horizontal.spike_enabled', 'multipath spike', _BOOL, False,
                   fault='is_true', continuous=True),
                _p('horizontal.spike_magnitude', 'spike mag (m)', _FLOAT, 10.0,
                   continuous=True, vmin=0.0, vmax=50.0, step=0.5),
                _p('horizontal.spike_probability', 'spike prob', _FLOAT, 0.02,
                   continuous=True, vmin=0.0, vmax=1.0, step=0.01),
                _p('horizontal.jump_enabled', 'jump', _BOOL, False,
                   fault='is_true', continuous=True),
                _p('horizontal.jump_magnitude', 'jump mag (m)', _FLOAT, 20.0,
                   continuous=True, vmin=0.0, vmax=100.0, step=1.0),
                _p('horizontal.jump_probability', 'jump prob', _FLOAT, 0.0,
                   continuous=True, vmin=0.0, vmax=1.0, step=0.01),
            ]}]
        ),
    },
}

_EPS = 1e-9


def _iter_params(node_schema):
    for section in node_schema['sections']:
        for spec in section['params']:
            yield section, spec


def _is_active(spec, value):
    rule = spec['fault']
    if rule is None or value is None:
        return False
    if rule == 'not_none':
        return value != 'none'
    if rule == 'is_false':
        return value is False
    if rule == 'is_true':
        return value is True
    if rule == 'nonzero':
        return abs(float(value)) > _EPS
    if rule == 'not_one':
        return abs(float(value) - 1.0) > _EPS
    return False


class FaultWebNode(Node):

    def __init__(self):
        super().__init__('fault_web')
        self.declare_parameter('port', 8080)
        self.declare_parameter('host', '0.0.0.0')
        port = int(self.get_parameter('port').value)
        host = str(self.get_parameter('host').value)

        # Two service clients per injector node.
        self._get_cli = {}
        self._set_cli = {}
        for key, ns in SCHEMA.items():
            node = ns['ros_node']
            self._get_cli[key] = self.create_client(
                GetParameters, f'{node}/get_parameters')
            self._set_cli[key] = self.create_client(
                SetParameters, f'{node}/set_parameters')

        # Shared state, guarded by _lock.
        self._lock = threading.Lock()
        self._values = {k: {} for k in SCHEMA}      # key -> {param: value}
        self._online = {k: False for k in SCHEMA}

        # Work handed from HTTP threads to the executor thread.
        self._set_queue = []                        # list of (key, [(name,val)])
        self._queue_lock = threading.Lock()

        # Ground-truth fault schedule for dataset export (aiasf_dataset):
        # republishes the same snapshot() payload already used by the
        # dashboard, so `ros2 bag record` captures it for free during a
        # manual recording session — no separate script/sidecar file needed.
        self._state_pub = self.create_publisher(String, 'fault_state', 10)

        self.create_timer(1.0, self._refresh)       # poll current values
        self.create_timer(0.1, self._drain_sets)    # apply queued writes
        self.create_timer(0.2, self._publish_state) # 5 Hz fault-state topic

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self._httpd.node = self
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever, daemon=True)
        self._http_thread.start()

        self.get_logger().info(
            f'fault_web ready — open http://localhost:{port}  '
            f'(serving on {host}:{port})')

    # ── executor-thread ROS work ───────────────────────────────────────────────
    def _refresh(self):
        for key, ns in SCHEMA.items():
            cli = self._get_cli[key]
            if not cli.service_is_ready():
                with self._lock:
                    self._online[key] = False
                continue
            names = [spec['name'] for _, spec in _iter_params(ns)]
            req = GetParameters.Request(names=names)
            future = cli.call_async(req)
            future.add_done_callback(
                lambda fut, k=key, nm=names: self._on_get(k, nm, fut))

    def _on_get(self, key, names, future):
        try:
            resp = future.result()
        except Exception:
            with self._lock:
                self._online[key] = False
            return
        vals = {}
        for name, pv in zip(names, resp.values):
            vals[name] = _pv_to_py(pv)
        with self._lock:
            self._values[key] = vals
            self._online[key] = True

    def _drain_sets(self):
        with self._queue_lock:
            pending, self._set_queue = self._set_queue, []
        for key, pairs in pending:
            cli = self._set_cli[key]
            if not cli.service_is_ready():
                continue
            params = []
            for name, value in pairs:
                params.append(Parameter(name=name, value=_py_to_pv(value)))
            cli.call_async(SetParameters.Request(parameters=params))

    def _publish_state(self):
        """Publish the current fault schedule (snapshot()) as JSON, for
        aiasf_dataset's fault-state labels. Reuses the values already cached
        by _refresh() — no extra parameter-service calls."""
        msg = String()
        msg.data = json.dumps(self.snapshot())
        self._state_pub.publish(msg)

    # ── called from HTTP threads ───────────────────────────────────────────────
    def snapshot(self):
        """Build the /api/state payload with active + disabled flags."""
        with self._lock:
            values = {k: dict(v) for k, v in self._values.items()}
            online = dict(self._online)

        out = {}
        for key, ns in SCHEMA.items():
            vals = values[key]
            # Resolve scope drivers (enable / mode) once per scope.
            enable_of, mode_of = {}, {}
            for section, spec in _iter_params(ns):
                if spec['role'] == 'enable':
                    enable_of[section['scope']] = vals.get(spec['name'])
                elif spec['role'] == 'mode':
                    mode_of[section['scope']] = vals.get(spec['name'])

            params = {}
            for section, spec in _iter_params(ns):
                scope = section['scope']
                value = vals.get(spec['name'])
                disabled, reason = self._disabled_state(
                    spec, enable_of.get(scope), mode_of.get(scope))
                params[spec['name']] = {
                    'value': value,
                    'active': _is_active(spec, value),
                    'disabled': disabled,
                    'reason': reason,
                }
            out[key] = {'online': online[key], 'params': params}
        return out

    @staticmethod
    def _disabled_state(spec, enable_val, mode_val):
        hard = (enable_val is False) or (mode_val in ('dropout', 'stuck'))
        if spec['continuous'] and hard:
            why = 'disabled' if enable_val is False else f'{mode_val} active'
            return True, f'overridden ({why})'
        if spec['role'] == 'intermittent' and mode_val != 'intermittent':
            return True, 'only used in intermittent mode'
        return False, None

    def enqueue_set(self, key, pairs):
        if key not in SCHEMA:
            return False
        with self._queue_lock:
            self._set_queue.append((key, pairs))
        return True

    def clean_pairs(self, key):
        """(name, value) pairs that restore every knob to its clean default."""
        pairs = []
        for _, spec in _iter_params(SCHEMA[key]):
            if spec['clean'] is not None:
                pairs.append((spec['name'], spec['clean']))
        return pairs

    def coerce(self, key, name, value):
        """Cast an incoming JSON value to the type the parameter expects."""
        for _, spec in _iter_params(SCHEMA[key]):
            if spec['name'] == name:
                if spec['kind'] == _BOOL:
                    return bool(value)
                if spec['kind'] == _FLOAT:
                    return float(value)
                return str(value)
        raise KeyError(name)


# ── parameter <-> python conversion ────────────────────────────────────────────
def _pv_to_py(pv: ParameterValue):
    t = pv.type
    if t == ParameterType.PARAMETER_BOOL:
        return pv.bool_value
    if t == ParameterType.PARAMETER_INTEGER:
        return pv.integer_value
    if t == ParameterType.PARAMETER_DOUBLE:
        return pv.double_value
    if t == ParameterType.PARAMETER_STRING:
        return pv.string_value
    return None


def _py_to_pv(value) -> ParameterValue:
    if isinstance(value, bool):
        return ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=value)
    if isinstance(value, float):
        return ParameterValue(type=ParameterType.PARAMETER_DOUBLE,
                              double_value=value)
    if isinstance(value, int):
        return ParameterValue(type=ParameterType.PARAMETER_INTEGER,
                              integer_value=value)
    return ParameterValue(type=ParameterType.PARAMETER_STRING,
                          string_value=str(value))


# ── HTTP handler ───────────────────────────────────────────────────────────────
def _index_path():
    return os.path.join(
        get_package_share_directory('husky_sensor_sim'), 'web', 'index.html')


class _Handler(BaseHTTPRequestHandler):

    def log_message(self, *args):  # silence default stderr logging
        pass

    @property
    def node(self) -> FaultWebNode:
        return self.server.node

    def _send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ('/', '/index.html'):
            try:
                with open(_index_path(), 'rb') as f:
                    body = f.read()
            except OSError:
                self.send_error(500, 'index.html not found')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/api/schema':
            self._send_json(SCHEMA)
        elif self.path == '/api/state':
            self._send_json(self.node.snapshot())
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        try:
            payload = json.loads(self.rfile.read(length) or b'{}')
        except json.JSONDecodeError:
            self._send_json({'ok': False, 'error': 'bad json'}, 400)
            return

        if self.path == '/api/set':
            try:
                key = payload['node']
                name = payload['name']
                value = self.node.coerce(key, name, payload['value'])
            except (KeyError, ValueError, TypeError) as e:
                self._send_json({'ok': False, 'error': str(e)}, 400)
                return
            ok = self.node.enqueue_set(key, [(name, value)])
            self._send_json({'ok': ok})

        elif self.path == '/api/reset':
            keys = [payload['node']] if payload.get('node') else list(SCHEMA)
            for key in keys:
                self.node.enqueue_set(key, self.node.clean_pairs(key))
            self._send_json({'ok': True, 'reset': keys})

        else:
            self.send_error(404)


def main(args=None):
    rclpy.init(args=args)
    node = FaultWebNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._httpd.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
