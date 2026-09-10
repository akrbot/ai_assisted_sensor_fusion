"""Readiness gates between launching the stack and trusting it.

`ros2 launch` returns as soon as the processes are spawned, which is long
before Gazebo has loaded the world, spawned the robot and started publishing
/clock. Starting the recorder or the driver at that point produces a bag whose
first tens of seconds are empty, or -- worse -- a driver that finds no injector
services and drives a full-length faultless run.

Each gate below is a thing that was actually observed to be missing, not a
defensive sleep: /clock advancing (sim is stepping), the injectors' parameter
services (faults can be applied), /gazebo/model_states (ground truth exists),
and finally a subscriber on every recorded topic (the recorder is attached).
"""

import time
from contextlib import contextmanager

import rclpy
from gazebo_msgs.msg import ModelStates
from rcl_interfaces.srv import GetParameters
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy

from .spec import ROS_NODE_OF

# Best-effort matches a best-effort *or* a reliable publisher, so it works
# regardless of which QoS the gazebo_ros plugin was built with.
_SENSOR_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)


class ReadinessProbe(Node):
    """A short-lived node that answers 'is the stack actually up yet?'.

    use_sim_time is set here so the node's own clock is the sim clock, which
    lets rclpy's TimeSource own the /clock subscription (and its QoS) instead
    of this module guessing at it.
    """

    def __init__(self, context):
        super().__init__(
            'scenario_readiness',
            context=context,
            parameter_overrides=[Parameter('use_sim_time', value=True)])
        self._executor = SingleThreadedExecutor(context=context)
        self._executor.add_node(self)
        self._model_states_seen = False
        self.create_subscription(
            ModelStates, '/gazebo/model_states',
            self._on_model_states, _SENSOR_QOS)
        self._get_cli = {
            key: self.create_client(GetParameters, f'{ros_node}/get_parameters')
            for key, ros_node in ROS_NODE_OF.items()
        }

    def _on_model_states(self, _msg):
        self._model_states_seen = True

    def _sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _spin(self, seconds=0.1):
        self._executor.spin_once(timeout_sec=seconds)

    # -- the gates ---------------------------------------------------------
    def wait_for_clock(self, timeout_sec):
        """Two distinct, increasing sim times -- i.e. the sim is stepping.

        A single non-zero reading is not enough: a paused Gazebo publishes a
        constant /clock quite happily, and the run would then hang forever in
        the driver's first tick rather than failing here.
        """
        deadline = time.monotonic() + timeout_sec
        first = None
        while time.monotonic() < deadline:
            self._spin()
            now = self._sim_now()
            if now <= 0.0:
                continue
            if first is None:
                first = now
            elif now > first:
                return True, f'/clock advancing ({first:.2f} -> {now:.2f})'
        return False, f'/clock did not advance within {timeout_sec:.0f}s'

    def wait_for_injectors(self, timeout_sec):
        deadline = time.monotonic() + timeout_sec
        missing = set(self._get_cli)
        while time.monotonic() < deadline and missing:
            self._spin()
            missing = {k for k in missing
                       if not self._get_cli[k].service_is_ready()}
        if missing:
            names = sorted(ROS_NODE_OF[k] for k in missing)
            return False, f'injector services never appeared: {names}'
        return True, 'all three injector parameter services up'

    def wait_for_model_states(self, timeout_sec):
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline and not self._model_states_seen:
            self._spin()
        if not self._model_states_seen:
            return False, f'no /gazebo/model_states within {timeout_sec:.0f}s'
        return True, '/gazebo/model_states flowing'

    def wait_for_subscribers(self, topics, timeout_sec):
        """Wait until something (the recorder) subscribes to every topic.

        Without this the driver can start -- and faults can fire -- before
        `ros2 bag record` has finished discovering topics, silently trimming
        the pre-onset segment the false-positive measurement depends on.
        """
        deadline = time.monotonic() + timeout_sec
        pending = list(topics)
        while time.monotonic() < deadline and pending:
            self._spin()
            pending = [t for t in pending if self.count_subscribers(t) < 1]
        if pending:
            return False, f'no subscriber on {pending} within {timeout_sec:.0f}s'
        return True, f'recorder subscribed to {len(topics)} topic(s)'


@contextmanager
def _probe():
    """A probe on its own ROS context, torn down when the check is done.

    A context reused across runs keeps the previous run's discovery graph, so
    the *dead* injectors of run N-1 can still look reachable at the start of
    run N -- the readiness gate would pass instantly and the driver would then
    write parameters into nothing. A fresh participant per check cannot.
    """
    ctx = rclpy.Context()
    rclpy.init(context=ctx)
    probe = None
    try:
        probe = ReadinessProbe(ctx)
        yield probe
    finally:
        if probe is not None:
            probe.destroy_node()
        rclpy.shutdown(context=ctx)


def wait_for_stack(timeout_sec=120.0, log=print):
    """Run the three launch-side gates. Returns (ok, reason)."""
    with _probe() as probe:
        for gate, budget in (
            (probe.wait_for_clock, timeout_sec),
            (probe.wait_for_injectors, timeout_sec),
            (probe.wait_for_model_states, timeout_sec),
        ):
            ok, detail = gate(budget)
            log(f'  readiness: {detail}')
            if not ok:
                return False, detail
        return True, 'stack ready'


def wait_for_recorder(topics, timeout_sec=30.0, log=print):
    with _probe() as probe:
        ok, detail = probe.wait_for_subscribers(topics, timeout_sec)
        log(f'  readiness: {detail}')
        return ok, detail
