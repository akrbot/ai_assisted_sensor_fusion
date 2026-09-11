"""Shape and capacity — RELIABILITY_MODEL_DESIGN.md §4."""

import torch

from aiasf_model.model import ReliabilityMLP


def test_output_shape_two_heads():
    model = ReliabilityMLP(in_dim=64, heads=['wheel', 'imu'])
    out = model(torch.randn(32, 64))
    assert out.shape == (32, 2)


def test_output_shape_three_heads():
    """ekf_global adds a gps head and 31 more input dims (§2.2)."""
    model = ReliabilityMLP(in_dim=95, heads=['wheel', 'imu', 'gps'])
    out = model(torch.randn(8, 95))
    assert out.shape == (8, 3)


def test_heads_are_independent():
    """A head's output must depend on its own parameters only.

    Perturbing head_imu must not move head_wheel's prediction — otherwise the
    per-sensor outputs are entangled and §3.1's per-sensor contract is a
    fiction.
    """
    model = ReliabilityMLP(in_dim=16, heads=['wheel', 'imu'])
    model.eval()
    x = torch.randn(4, 16)
    before = model(x)
    with torch.no_grad():
        for p in model.head_modules['imu'].parameters():
            p.add_(1.0)
    after = model(x)
    assert torch.allclose(before[:, 0], after[:, 0])
    assert not torch.allclose(before[:, 1], after[:, 1])


def test_output_is_linear_and_unbounded():
    """§3.2: linear output, no activation, no clamping.

    The log space is unbounded by design; a squashed output would reintroduce
    the saturation that choosing log R over `w` exists to avoid. Large weights
    must therefore produce large-magnitude outputs, and both signs must occur.
    """
    model = ReliabilityMLP(in_dim=8, heads=['wheel'], dropout=0.0)
    model.eval()
    with torch.no_grad():
        final = model.head_modules['wheel'][-1]
        final.weight.mul_(0.0).add_(50.0)
        final.bias.mul_(0.0)
    out = model(torch.randn(64, 8))
    assert out.abs().max().item() > 10.0, 'output appears to be squashed'


def test_parameter_count_matches_design_doc():
    """§4 records ~42.0 k params for local (2 heads), ~54.3 k for global."""
    local = ReliabilityMLP(in_dim=64, heads=['wheel', 'imu'])
    glob = ReliabilityMLP(in_dim=95, heads=['wheel', 'imu', 'gps'])
    assert 40_000 < local.num_parameters() < 44_000, local.num_parameters()
    assert 52_000 < glob.num_parameters() < 57_000, glob.num_parameters()


def test_depth_and_width_are_configurable():
    """§4: width/depth/dropout are config values, not constants."""
    narrow = ReliabilityMLP(in_dim=64, heads=['wheel'], hidden=32, depth=1)
    wide = ReliabilityMLP(in_dim=64, heads=['wheel'], hidden=256, depth=3)
    assert narrow.num_parameters() < wide.num_parameters()
    assert narrow(torch.randn(2, 64)).shape == (2, 1)
    assert wide(torch.randn(2, 64)).shape == (2, 1)
