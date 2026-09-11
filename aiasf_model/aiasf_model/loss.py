"""Masked Huber on the log target — RELIABILITY_MODEL_DESIGN.md §4.2.

    L = sum_s  m_s * Huber_delta(y_hat_s - y_s)  /  sum_s m_s      delta = 1.0

WHY MASKED. `label_computation.windowed_mse_label` returns NaN when zero
residual samples fell in the window — a dropout longer than the 4.0 s window.
That is a genuine "no label", not a zero, so the head's contribution is dropped
rather than imputed.

THE TWO MASKS ARE NOT THE SAME TENSOR. This loss mask (`label_mask_<sensor>`)
is related to but distinct from §2.4's presence mask (`present_<sensor>`): a
sensor can be present in the features and still have an unusable label. The
assembler materializes both separately and they are kept that way here.

WHY HUBER, NOT MSE. The log labels carry a heavy lower tail (§6.2: a parked
robot scores as flawlessly reliable, log R around -27). Huber caps those
outliers' gradient contribution instead of letting them dominate the batch.
"""

import torch
import torch.nn.functional as F


def masked_huber(pred, target, mask, delta=1.0):
    """Mean Huber over unmasked (prediction, target) pairs.

    `pred`, `target` and `mask` are all `(B, n_heads)`. `mask` is 1 where the
    label is usable and 0 where it is NaN.

    NOTE ON NaN. `target` must already be NaN-free — `data.py` substitutes
    zeros wherever the mask is 0, because multiplying a NaN by a zero mask
    still yields NaN and would poison the backward pass. This function
    defensively re-substitutes rather than trusting that, since a NaN reaching
    the optimizer surfaces as a silently dead model many epochs later.
    """
    if pred.shape != target.shape:
        raise ValueError(
            f'pred {tuple(pred.shape)} and target {tuple(target.shape)} '
            f'must have the same shape')
    if pred.shape != mask.shape:
        raise ValueError(
            f'pred {tuple(pred.shape)} and mask {tuple(mask.shape)} '
            f'must have the same shape')

    mask = mask.to(pred.dtype)
    target = torch.nan_to_num(target, nan=0.0)

    per_element = F.huber_loss(pred, target, reduction='none', delta=delta)
    denom = mask.sum()
    if denom == 0:
        # A whole batch of unusable labels. Return a zero that still carries
        # grad, so the training loop sees a finite loss instead of a NaN that
        # would propagate into every weight on the next step.
        return (pred * 0.0).sum()
    return (per_element * mask).sum() / denom


def masked_huber_per_head(pred, target, mask, delta=1.0):
    """Same quantity, but not pooled across heads — `(n_heads,)`.

    Used for reporting: §6 asks for per-sensor error, and a pooled number hides
    one head failing while the other carries the average.
    """
    mask = mask.to(pred.dtype)
    target = torch.nan_to_num(target, nan=0.0)
    per_element = F.huber_loss(pred, target, reduction='none', delta=delta)
    denom = mask.sum(dim=0)
    return (per_element * mask).sum(dim=0) / denom.clamp(min=1.0)
