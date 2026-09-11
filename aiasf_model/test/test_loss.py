"""Masked Huber — RELIABILITY_MODEL_DESIGN.md §4.2."""

import pytest
import torch

from aiasf_model.loss import masked_huber, masked_huber_per_head


def test_full_mask_matches_plain_huber():
    pred, target = torch.randn(16, 2), torch.randn(16, 2)
    mask = torch.ones(16, 2)
    expected = torch.nn.functional.huber_loss(pred, target, delta=1.0)
    assert torch.allclose(masked_huber(pred, target, mask), expected)


def test_masked_head_is_ignored():
    """Loss with one head masked out equals the single-head loss."""
    pred, target = torch.randn(16, 2), torch.randn(16, 2)
    mask = torch.zeros(16, 2)
    mask[:, 0] = 1.0
    both = masked_huber(pred, target, mask)
    only_first = torch.nn.functional.huber_loss(
        pred[:, 0], target[:, 0], delta=1.0)
    assert torch.allclose(both, only_first)


def test_nan_label_in_masked_slot_does_not_poison_gradients():
    """The trap this whole masking scheme exists for.

    `label_computation.windowed_mse_label` returns NaN when a dropout longer
    than the 4.0 s window leaves the residual window empty. Multiplying that
    NaN by a zero mask still yields NaN — masking alone does not neutralize it
    — so the loss must substitute before multiplying.
    """
    pred = torch.randn(8, 2, requires_grad=True)
    target = torch.randn(8, 2)
    target[3, 1] = float('nan')
    mask = torch.ones(8, 2)
    mask[3, 1] = 0.0

    loss = masked_huber(pred, target, mask)
    assert torch.isfinite(loss), 'NaN label leaked into the loss'
    loss.backward()
    assert torch.isfinite(pred.grad).all(), 'NaN label leaked into gradients'


def test_all_masked_batch_returns_finite_loss_with_grad():
    """A whole batch of unusable labels must not produce a NaN division."""
    pred = torch.randn(4, 2, requires_grad=True)
    loss = masked_huber(pred, torch.randn(4, 2), torch.zeros(4, 2))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_huber_caps_outlier_contribution():
    """Huber, not MSE — the log labels carry a heavy lower tail (§6.2).

    A parked robot scores log R about -27. Under MSE that single row would
    dominate the batch; under Huber its gradient is capped at delta.
    """
    pred = torch.zeros(1, 1, requires_grad=True)
    target = torch.tensor([[-27.0]])
    masked_huber(pred, target, torch.ones(1, 1), delta=1.0).backward()
    assert pytest.approx(1.0, abs=1e-6) == abs(pred.grad.item())


def test_per_head_reports_each_sensor_separately():
    pred, target = torch.zeros(4, 2), torch.zeros(4, 2)
    target[:, 1] = 2.0
    per_head = masked_huber_per_head(pred, target, torch.ones(4, 2))
    assert per_head.shape == (2,)
    assert per_head[0].item() == pytest.approx(0.0)
    assert per_head[1].item() > 0.0


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        masked_huber(torch.randn(4, 2), torch.randn(4, 3), torch.ones(4, 2))
    with pytest.raises(ValueError):
        masked_huber(torch.randn(4, 2), torch.randn(4, 2), torch.ones(4, 3))
