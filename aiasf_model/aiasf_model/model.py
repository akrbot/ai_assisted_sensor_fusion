"""ReliabilityMLP — RELIABILITY_MODEL_DESIGN.md §4, verbatim.

    x -> Linear(in_dim -> 128) -> LayerNorm -> ReLU -> Dropout(0.1)   } shared
      -> Linear(128 -> 128)    -> LayerNorm -> ReLU -> Dropout(0.1)   } trunk
      -> head_<sensor> : Linear(128 -> 64) -> ReLU -> Linear(64 -> 1)

WHY A SHARED TRUNK, NOT PER-SENSOR MODELS (§4.1). The cross-sensor features are
only informative *jointly*: `xcheck_odom_yawrate_minus_gyro_z` says the
wheel-implied yaw rate and the gyro disagree, but not WHICH of the two is
lying. Resolving that requires seeing both sensors' own features at once, and a
per-sensor model is architecturally incapable of it. The trunk is the
structural commitment to PROJECT_PLAN.md §2.4's novelty claim, which is also
why the cross-sensor block must not be dropped under time pressure.

WHY A LINEAR OUTPUT (§3.2). The target is log R, which is unbounded by design.
Squashing or clamping it would reintroduce exactly the saturation that choosing
log R over the weight `w` exists to avoid — 77.6 % of wheel `w` values sit at
the floor. Clipping happens at inference (§5), outside the model.
"""

import torch
from torch import nn


class ReliabilityMLP(nn.Module):
    """Shared trunk, one linear-output regression head per sensor.

    `in_dim` and `heads` come from the dataset manifest (§2.2: the width is
    derived from the EKF config, never hard-coded). Output is `(B, n_heads)`
    in `heads` order.
    """

    def __init__(self, in_dim, heads, hidden=128, depth=2, dropout=0.1,
                 head_hidden=64):
        super().__init__()
        if in_dim <= 0:
            raise ValueError(f'in_dim must be positive, got {in_dim}')
        if not heads:
            raise ValueError('at least one head is required (one per sensor)')
        if depth < 1:
            raise ValueError(f'depth must be >= 1, got {depth}')

        self.in_dim = in_dim
        self.heads = list(heads)

        layers, width = [], in_dim
        for _ in range(depth):
            layers += [
                nn.Linear(width, hidden),
                nn.LayerNorm(hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            width = hidden
        self.trunk = nn.Sequential(*layers)

        # A ModuleDict keyed by sensor name, so a checkpoint records which head
        # is which rather than leaving it to positional convention.
        self.head_modules = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(hidden, head_hidden),
                nn.ReLU(),
                nn.Linear(head_hidden, 1),
            )
            for name in self.heads
        })

    def forward(self, x):
        h = self.trunk(x)
        # Concatenated in `self.heads` order, matching the manifest's `sensors`
        # order, which is what `label_columns` and `mask_columns` follow too.
        return torch.cat([self.head_modules[name](h) for name in self.heads],
                         dim=-1)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_config(cls, config):
        return cls(in_dim=config.in_dim, heads=config.sensors,
                   hidden=config.hidden, depth=config.depth,
                   dropout=config.dropout, head_hidden=config.head_hidden)
