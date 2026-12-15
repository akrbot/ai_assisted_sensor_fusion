"""The scenario spec: what one run drives, what it injects, and when.

A spec is a plain dict (YAML or JSON on disk) consumed by `scenario_driver`
and echoed into the bag's `scenario.json` (MVP_EXECUTION_PLAN.md 4.3). The
fault half of it is validated against `husky_sensor_sim.fault_web.SCHEMA` --
the same table the dashboard renders from -- so a typo'd parameter name fails
here, before a 150 s sim run is spent producing a bag with no fault in it.

That validation is the reason this module exists at all. A `SetParameters`
call on an undeclared name does not raise: it returns `successful=False` in a
response nobody was awaiting, and the run completes looking perfectly healthy.
"""

import json
import os

import yaml

# fault_web owns the parameter table for all three injectors. Re-deriving the
# names here would create a second copy to keep in sync (plan T2).
from husky_sensor_sim.fault_web import SCHEMA, _iter_params

NODE_KEYS = tuple(SCHEMA)                       # 'encoders', 'imu', 'gps'
ROS_NODE_OF = {k: v['ros_node'] for k, v in SCHEMA.items()}

MOTION_PATTERNS = ('straight', 'figure8', 'circle')


def _param_index():
    """{node_key: {param_name: spec}} flattened from SCHEMA's sections."""
    out = {}
    for key, node_schema in SCHEMA.items():
        out[key] = {spec['name']: spec for _, spec in _iter_params(node_schema)}
    return out


PARAM_INDEX = _param_index()


def coerce_value(node_key, name, value):
    """Return `value` typed as the injector declared it.

    YAML gives us `1` where the injector declared `1.0`, and rcl rejects an
    INTEGER assignment to a DOUBLE parameter -- again without raising anywhere
    the caller can see it. Coercing against the schema's `kind` closes that.
    """
    try:
        spec = PARAM_INDEX[node_key][name]
    except KeyError:
        known = sorted(PARAM_INDEX.get(node_key, {}))
        if node_key not in PARAM_INDEX:
            raise ValueError(
                f'unknown fault node {node_key!r}; known: {list(NODE_KEYS)}') from None
        raise ValueError(
            f'{node_key}: no such parameter {name!r}. '
            f'Known parameters: {known}') from None

    kind = spec['kind']
    if kind == 'bool':
        if not isinstance(value, bool):
            raise ValueError(f'{node_key}.{name} is a bool, got {value!r}')
        return value
    if kind == 'float':
        return float(value)
    if kind == 'enum':
        if value not in spec['options']:
            raise ValueError(
                f'{node_key}.{name}={value!r} is not one of {spec["options"]}')
        return str(value)
    raise ValueError(f'{node_key}.{name}: unhandled kind {kind!r}')


def validate_schedule(schedule):
    """Normalize + type-check `[{t, node, params}, ...]`, sorted by onset."""
    out = []
    for i, entry in enumerate(schedule):
        missing = {'t', 'node', 'params'} - set(entry)
        if missing:
            raise ValueError(
                f'schedule[{i}]: missing {sorted(missing)}; '
                f'each entry needs t, node and params')
        node_key = entry['node']
        if node_key not in SCHEMA:
            raise ValueError(
                f'schedule[{i}]: unknown node {node_key!r}; '
                f'known: {list(NODE_KEYS)}')
        params = {name: coerce_value(node_key, name, val)
                  for name, val in entry['params'].items()}
        if not params:
            raise ValueError(f'schedule[{i}]: empty params -- a no-op stage')
        out.append({'t': float(entry['t']), 'node': node_key, 'params': params})
    return sorted(out, key=lambda e: e['t'])


class ScenarioSpec:
    """One run: how to drive, what to inject, and the metadata the split needs.

    `fault_family` / `fault_magnitude_level` are carried through untouched from
    the matrix into `scenario.json`; the assembler (T7) holds out whole
    (family, level) cells, so they are part of the contract, not decoration.
    """

    def __init__(self, data):
        for field in ('run_id', 'motion_pattern', 'duration_sec'):
            if field not in data:
                raise ValueError(f'scenario spec: missing required {field!r}')

        self.run_id = str(data['run_id'])
        self.motion_pattern = str(data['motion_pattern'])
        if self.motion_pattern not in MOTION_PATTERNS:
            raise ValueError(
                f'motion_pattern {self.motion_pattern!r} not in {MOTION_PATTERNS}')

        self.duration_sec = float(data['duration_sec'])
        if self.duration_sec <= 0:
            raise ValueError(f'duration_sec must be > 0, got {self.duration_sec}')

        self.schedule = validate_schedule(data.get('schedule', []))
        late = [e['t'] for e in self.schedule if e['t'] >= self.duration_sec]
        if late:
            raise ValueError(
                f'{self.run_id}: schedule onsets {late} fall at or after '
                f'duration_sec={self.duration_sec} -- they would never fire')

        self.fault_family = str(data.get('fault_family', 'clean'))
        self.fault_magnitude_level = int(data.get('fault_magnitude_level', 0))
        self.compound = bool(data.get('compound', False))
        self.seed = int(data.get('seed', -1))
        self.world_file = str(data.get('world_file', 'empty.world'))
        self.cmd_vel_topic = str(data.get('cmd_vel_topic', '/cmd_vel'))
        self.publish_rate_hz = float(data.get('publish_rate_hz', 20.0))

    @property
    def fault_params(self):
        """Every parameter this run applies, flattened as `node.param -> value`."""
        return {f'{e["node"]}.{name}': val
                for e in self.schedule for name, val in e['params'].items()}

    def to_dict(self):
        return {
            'run_id': self.run_id,
            'motion_pattern': self.motion_pattern,
            'duration_sec': self.duration_sec,
            'fault_family': self.fault_family,
            'fault_magnitude_level': self.fault_magnitude_level,
            'compound': self.compound,
            'seed': self.seed,
            'world_file': self.world_file,
            'cmd_vel_topic': self.cmd_vel_topic,
            'publish_rate_hz': self.publish_rate_hz,
            'schedule': self.schedule,
            'fault_params': self.fault_params,
        }


def load_spec(path):
    """Load a spec from YAML or JSON (both parse through yaml.safe_load)."""
    with open(os.path.expanduser(path)) as f:
        return ScenarioSpec(yaml.safe_load(f))


def dump_spec(spec, path):
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(spec.to_dict(), f, indent=2)
    return path
