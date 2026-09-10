"""Seeding regression tests.

Deliberately ROS-free: they exercise the fault models' RNG consumption
directly, which is what determinism actually depends on. The rclpy plumbing in
seeding.apply_seed is a two-line parameter read and is covered by launching the
node, not here.
"""

import random

from husky_sensor_sim.encoder_model import EncoderFaultModel
from husky_sensor_sim.imu_fault_model import ImuFaultModel


def _encoder_stream(seed, n=200):
    random.seed(seed)
    enc = EncoderFaultModel('front_left')
    enc.noise_sigma = 0.3
    enc.spike_enabled = True
    enc.spike_probability = 0.05
    enc.spike_magnitude = 5.0
    return [enc.process(1.0) for _ in range(n)]


def test_same_seed_reproduces_encoder_noise():
    assert _encoder_stream(42) == _encoder_stream(42)


def test_different_seeds_diverge():
    assert _encoder_stream(42) != _encoder_stream(43)


def test_seeding_covers_four_encoders_sharing_one_stream():
    """noisy_wheel_odom holds four models sharing the process-global `random`.
    Determinism relies on a fixed call order, not on per-model streams."""
    def run():
        random.seed(7)
        encs = []
        for name in ('front_left', 'front_right', 'rear_left', 'rear_right'):
            e = EncoderFaultModel(name)
            e.noise_sigma = 0.1
            encs.append(e)
        return [e.process(1.0) for _ in range(50) for e in encs]

    assert run() == run()


def test_intermittent_drops_are_reproducible():
    """`should_publish` consumes randomness too — an intermittent-fault run is
    only reproducible if the drop pattern is."""
    def run():
        random.seed(11)
        m = ImuFaultModel()
        m.failure_mode = 'intermittent'
        m.intermittent_drop_prob = 0.3
        return [m.should_publish() for _ in range(300)]

    a, b = run(), run()
    assert a == b
    assert False in a, 'drop_prob=0.3 should drop some messages'


def test_deterministic_faults_need_no_seed():
    """bias/scale/dropout/stuck draw no randomness, so they reproduce even
    unseeded — this is why only part of the run matrix depends on the seed."""
    def run():
        enc = EncoderFaultModel('rear_left')
        enc.bias = 0.15
        enc.scale = 1.05
        return [enc.process(1.0) for _ in range(20)]

    random.seed()          # explicitly unseeded / entropy
    a = run()
    random.seed()
    assert run() == a
