#!/usr/bin/env python3
"""Drive one scenario: an open-loop motion pattern plus a sim-time fault schedule.

This is the node that replaces both halves of the manual workflow -- the
joystick and the fault dashboard. It publishes /cmd_vel from a pure function of
sim time (`motion.py`) and applies fault parameters at scheduled sim times over
`rcl_interfaces/srv/SetParameters`, which is the same mechanism `fault_web`
uses for its sliders (`fault_web.py:_drain_sets`).

It records what it *actually* applied, with the sim timestamp of each call, and
writes that to `--applied-out` for the orchestrator to fold into
`scenario.json`. That record -- not the `fault_*__active` CSV columns -- is the
reference for detection-latency measurement: `fault_web` polls parameters at
1 Hz and publishes at 5 Hz, so onset in `/fault_state` is quantized to roughly
+/-1 s (MVP_EXECUTION_PLAN.md 4.3).

  ros2 run aiasf_scenarios scenario_driver --spec run.json \
      --applied-out applied.json --ros-args -p use_sim_time:=true
"""

import argparse
import json
import os
import sys

import rclpy
from geometry_msgs.msg import Twist
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

# fault_web already owns py -> ParameterValue conversion for exactly these
# parameter types; a second copy would be a second thing to get wrong.
from husky_sensor_sim.fault_web import _py_to_pv

from .motion import get_pattern
from .spec import ROS_NODE_OF, load_spec

# How long to wait for the injectors' set_parameters services at startup.
SERVICE_WAIT_SEC = 30.0
# Zero-Twist messages sent on exit. sim.launch.py does not start
# cmd_vel_watchdog -- only joystick_teleop.launch.py does -- so nothing else
# will stop the robot, and a single message can be lost.
STOP_REPEATS = 5


class ScenarioDriver(Node):

    def __init__(self, spec, applied_out):
        super().__init__('scenario_driver')
        self.spec = spec
        self.applied_out = applied_out

        self._pattern = get_pattern(spec.motion_pattern)
        self._cmd_pub = self.create_publisher(Twist, spec.cmd_vel_topic, 10)

        # One client per injector node the schedule actually touches.
        self._set_cli = {}
        for node_key in sorted({e['node'] for e in spec.schedule}):
            self._set_cli[node_key] = self.create_client(
                SetParameters, f'{ROS_NODE_OF[node_key]}/set_parameters')

        self._pending = list(spec.schedule)   # sorted by t, drained in place
        self.applied = []                     # what actually went out
        self._t0 = None
        self.done = False
        self.failed_reason = None
        self._timer = None

    # -- startup -----------------------------------------------------------
    def check_sim_time(self):
        """Refuse to run on wall time.

        Every timestamp this node reasons about -- schedule onsets, the motion
        phase, the duration cutoff -- is sim time, and the bag is recorded with
        --use-sim-time. Running on wall time would silently produce a run whose
        fault onsets do not line up with anything in the bag.
        """
        if not self.get_parameter('use_sim_time').value:
            self.failed_reason = (
                'use_sim_time is false; run with -p use_sim_time:=true')
            return False
        return True

    def wait_for_injectors(self, timeout_sec=SERVICE_WAIT_SEC):
        """Block until every injector we intend to write to is reachable.

        A SetParameters call to an absent service is dropped without raising,
        so without this a missing injector yields a full-length bag with no
        fault in it -- indistinguishable at a glance from a clean run.
        """
        for node_key, cli in self._set_cli.items():
            if not cli.wait_for_service(timeout_sec=timeout_sec):
                self.failed_reason = (
                    f'{ROS_NODE_OF[node_key]}/set_parameters never came up '
                    f'within {timeout_sec:.0f}s')
                return False
            self.get_logger().info(f'injector ready: {ROS_NODE_OF[node_key]}')
        return True

    def start(self):
        """Start the drive timer.

        The timer runs on the node clock, which is the sim clock here, so it
        does not tick until /clock advances and the motion is sampled at fixed
        sim-time intervals rather than at whatever rate the sim happens to run.
        """
        period = 1.0 / self.spec.publish_rate_hz
        self._timer = self.create_timer(period, self._tick)
        self.get_logger().info(
            f'{self.spec.run_id}: {self.spec.motion_pattern} for '
            f'{self.spec.duration_sec:.0f}s sim, '
            f'{len(self._pending)} fault stage(s)')

    # -- per-tick ----------------------------------------------------------
    def _sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _tick(self):
        now = self._sim_now()
        if now <= 0.0:
            return                      # /clock has not produced a time yet
        if self._t0 is None:
            self._t0 = now
            self.get_logger().info(f'sim t0 = {now:.3f}')

        elapsed = now - self._t0
        self._apply_due(elapsed, now)

        v, omega = self._pattern(elapsed)
        msg = Twist()
        msg.linear.x = v
        msg.angular.z = omega
        self._cmd_pub.publish(msg)

        if elapsed >= self.spec.duration_sec:
            self._timer.cancel()
            self.done = True

    def _apply_due(self, elapsed, sim_now):
        while self._pending and self._pending[0]['t'] <= elapsed:
            entry = self._pending.pop(0)
            self._send(entry, elapsed, sim_now)

    def _send(self, entry, elapsed, sim_now):
        cli = self._set_cli[entry['node']]
        params = [Parameter(name=n, value=_py_to_pv(v))
                  for n, v in entry['params'].items()]
        record = {
            'node': entry['node'],
            'ros_node': ROS_NODE_OF[entry['node']],
            'params': entry['params'],
            't_scheduled': entry['t'],
            't_applied': elapsed,          # sim seconds since t0
            't_applied_abs': sim_now,      # absolute sim time, matches the bag
            'ok': None,
            'reason': None,
        }
        self.applied.append(record)
        self.get_logger().info(
            f't={elapsed:6.2f}s  {entry["node"]} <- {entry["params"]}')

        future = cli.call_async(SetParameters.Request(parameters=params))
        future.add_done_callback(lambda fut, r=record: self._on_set(r, fut))

    def _on_set(self, record, future):
        """Record the outcome. A rejected set is a failed run, not a warning.

        The injectors reject a runtime `seed` change on purpose
        (`seeding.seed_change_rejection`), and a mistyped value is rejected by
        rcl; either way the bag would not contain the fault the matrix says it
        contains.
        """
        try:
            results = future.result().results
        except Exception as exc:
            record['ok'] = False
            record['reason'] = f'service call failed: {exc}'
        else:
            bad = [r.reason for r in results if not r.successful]
            record['ok'] = not bad
            record['reason'] = '; '.join(bad) if bad else None

        if not record['ok']:
            self.get_logger().error(
                f'fault stage REJECTED ({record["params"]}): {record["reason"]}')
            self.failed_reason = f'set_parameters rejected: {record["reason"]}'

    # -- shutdown ----------------------------------------------------------
    def stop_robot(self):
        """Publish a zero Twist repeatedly. Nothing else will stop the robot."""
        for _ in range(STOP_REPEATS):
            self._cmd_pub.publish(Twist())
            rclpy.spin_once(self, timeout_sec=0.05)

    def write_applied(self):
        if not self.applied_out:
            return
        path = os.path.expanduser(self.applied_out)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as f:
            json.dump({
                'run_id': self.spec.run_id,
                'sim_t0': self._t0,
                'applied_schedule': self.applied,
                'unapplied': self._pending,
            }, f, indent=2)


def main(argv=None):
    argv = remove_ros_args(sys.argv if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', required=True, help='scenario spec (YAML or JSON)')
    p.add_argument('--applied-out', default=None,
                   help='where to write the actually-applied schedule')
    args = p.parse_args(argv[1:])

    spec = load_spec(args.spec)

    rclpy.init()
    node = ScenarioDriver(spec, args.applied_out)
    try:
        if not node.check_sim_time() or not node.wait_for_injectors():
            node.get_logger().error(node.failed_reason)
            return 1

        node.start()
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        node.failed_reason = 'interrupted'
    finally:
        try:
            node.stop_robot()
            node.write_applied()
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

    if node.failed_reason:
        print(f'scenario_driver: FAILED -- {node.failed_reason}', file=sys.stderr)
        return 1
    if node._pending:
        print(f'scenario_driver: FAILED -- {len(node._pending)} fault stage(s) '
              f'never fired', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
