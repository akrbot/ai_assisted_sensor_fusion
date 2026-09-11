"""log R_hat -> reliability weight -> effective R.

RELIABILITY_MODEL_DESIGN.md §5:

    ratio = exp(y_hat_s)                        dimensionless, vs nominal
    w_s   = clip(1 / ratio, w_min=0.05, 1.0)    mirrors
                                                reliability_weight_from_label
    R_eff = R_base / w_s                        §4.3 linear inverse

THIS LIVES OUTSIDE THE MODEL, DELIBERATELY. PROJECT_PLAN.md §4.3 keeps three
candidate reliability->R mappings (linear inverse, exponential, gating) as a
tunable, comparable component. Training on log R rather than on `w` means all
three are drop-in against the SAME trained weights with no retraining — that
decoupling is the whole point of §7A.2's target choice and must be preserved.
So new mappings are added here as siblings of `r_eff_linear_inverse`; none of
them belong in `model.py`.

Pure numpy, no torch: an EKF applying a mapping to an already-produced
prediction should not have to import a deep learning framework.
"""

import numpy as np

W_MIN = 0.05
W_MAX = 1.0


def ratio_from_log(log_ratio):
    """exp(y_hat) — how many times worse than nominal this sensor is.

    Overflow to +inf is expected, not exceptional: the output layer is
    unbounded (§3.2), so an untrained or diverged model can emit a large
    positive log ratio. `reliability_weight` clips 1/inf to the floor, which is
    the right answer — "this sensor is as bad as the mapping can express".
    """
    with np.errstate(over='ignore'):
        return np.exp(np.asarray(log_ratio, dtype=float))


def reliability_weight(log_ratio, w_min=W_MIN, w_max=W_MAX):
    """clip(1 / ratio, w_min, w_max).

    `log_ratio == 0` (exactly nominal) gives w == 1.0; larger values shrink the
    weight toward the floor. The floor exists so a sensor the model believes is
    catastrophic is de-weighted, never fully removed.
    """
    ratio = ratio_from_log(log_ratio)
    with np.errstate(divide='ignore', over='ignore'):
        w = np.where(ratio > 0, 1.0 / ratio, w_max)
    return np.clip(w, w_min, w_max)


def r_eff_linear_inverse(r_base, log_ratio, w_min=W_MIN, w_max=W_MAX):
    """R_eff = R_base / w — PROJECT_PLAN.md §4.3's default mapping."""
    w = reliability_weight(log_ratio, w_min=w_min, w_max=w_max)
    return np.asarray(r_base, dtype=float) / w


def predict_log_ratio(model, x, batch_size=4096):
    """Run the model in eval mode and return `(N, n_heads)` as numpy.

    Eval mode matters: the trunk carries Dropout, and leaving it on makes the
    prediction depend on the RNG state.
    """
    import torch

    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            outputs.append(model(x[start:start + batch_size]))
    return torch.cat(outputs, dim=0).numpy() if outputs else np.empty((0, 0))
