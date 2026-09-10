"""Deterministic seeding for the fault injectors.

Every fault model in this package draws its randomness from Python's
module-global `random` (`encoder_model.py`, `imu_fault_model.py`,
`gps_fault_model.py`), which is seeded from OS entropy at interpreter startup.
Without an explicit seed there is no value to record and no way to reproduce a
run's fault realization — and `PROJECT_PLAN.md` §6 and
`RELIABILITY_MODEL_DESIGN.md` §4.3 both require "fixed seeds, reported".

Each injector runs in its own process (three separate `Node` entries in
`husky_bringup/launch/sim.launch.py`), so seeding the process-global `random`
here is sufficient and per-node independent — the fault models do not need to
carry their own `random.Random` instances. `noisy_wheel_odom` holds four
`EncoderFaultModel`s sharing the one stream; they are called in a fixed order
per `/joint_states` message, so the sequence stays deterministic.

WHAT THIS DOES AND DOES NOT GUARANTEE
-------------------------------------
Given a seed, the RNG *stream* is deterministic. Bit-exact replay of a whole
run is a stronger claim that this does not deliver, because the position in
that stream depends on how many sensor messages arrive — and Gazebo's own
IMU/GPS plugins add Gaussian noise from Gazebo's internal RNG
(`husky_description/urdf/imu.xacro`), reachable only via `gzserver --seed`.

So: this makes the injector's contribution reproducible and gives a seed worth
recording in a run manifest. The reproducible artifact of a data-collection run
remains the recorded bag, not the ability to re-run the sim and get the same
bytes. Do not claim more than that in a writeup.
"""

import random

from rcl_interfaces.msg import SetParametersResult

SEED_PARAM = 'seed'
UNSEEDED = -1


def apply_seed(node, default: int = UNSEEDED):
    """Declare the `seed` parameter on `node` and apply it to `random`.

    Call once from `__init__`, before any subscription is created, so no
    message callback can consume randomness ahead of the seeding.

    A negative seed (the default) means "leave `random` unseeded" — the
    historical behaviour, kept as the default so interactive/dashboard use is
    unchanged. Returns the applied seed, or None when unseeded.
    """
    node.declare_parameter(SEED_PARAM, default)
    seed = int(node.get_parameter(SEED_PARAM).value)

    if seed < 0:
        node.get_logger().info(
            'seed: unseeded — fault noise/spikes/drops are nondeterministic. '
            'Pass seed:=<n> for a reproducible run.')
        return None

    random.seed(seed)
    node.get_logger().info(f'seed: {seed} — random seeded at startup.')
    return seed


def seed_change_rejection(node, params):
    """A failed `SetParametersResult` if `params` tries to change the seed.

    The injectors accept live `ros2 param set` for every fault knob, so a user
    could reasonably expect `seed` to behave the same way. It cannot: reseeding
    mid-run splices two streams together, leaving the run reproducible under
    neither the old seed nor the new one.

    This *rejects* rather than ignores, so the value in the parameter store
    keeps matching the value actually applied to `random` — ignoring it would
    let `ros2 param get seed` report a number that never seeded anything, which
    is worse than an error, since the seed is recorded into run manifests.

    Returns None when no seed change is present, so callers can fall through to
    their normal handling.
    """
    for p in params:
        if p.name == SEED_PARAM:
            reason = ('seed is applied at startup only; relaunch the node to '
                      'change it')
            node.get_logger().warn(f'rejected seed change to {p.value!r}: {reason}')
            return SetParametersResult(successful=False, reason=reason)
    return None
