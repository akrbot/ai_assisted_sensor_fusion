"""Training hyperparameters and the T7 dataset contract.

RELIABILITY_MODEL_DESIGN.md §4 is explicit that width, depth and dropout are
*config values, not constants* — 128x2 was sized for a training set in the tens
of thousands of windows (§8), and the final size is meant to be re-checked once
the run matrix exists. Nothing here is baked into `model.py`.

The dataset contract is read from `dataset_manifest.json` rather than restated.
§2.2 requires the input width be derived from the EKF config, never hard-coded,
and the assembler already resolved it (64 for ekf_local/int, 95 for
ekf_global/int).
"""

import json
import os
from dataclasses import dataclass, asdict, field

# §2.3: never inputs. `excluded_raw_cov_*` is the injector's own covariance —
# the cheat (PROJECT_PLAN.md §2.2). `stamp` would leak scenario identity.
FORBIDDEN_FEATURE_PREFIXES = (
    'excluded_raw_cov_', 'diag_', 'fault_', 'label_', 'w_label_',
    'log_label_',
)
FORBIDDEN_FEATURE_NAMES = ('tick', 'stamp', 'sensor_id', 'run_id', 'split')

# Carried through to predictions so T10 can stratify by fault family and
# measure detection latency without re-reading the split CSVs.
META_COLUMNS = (
    'run_id', 'split', 'motion_pattern', 'fault_family',
    'fault_magnitude_level', 'compound', 'seed', 'onset_stamp', 't_rel',
)


@dataclass
class TrainConfig:
    """§4 architecture + §4.3 training setup."""

    # Architecture (§4)
    hidden: int = 128
    depth: int = 2
    dropout: float = 0.1
    head_hidden: int = 64

    # Optimization (§4.3)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 300
    warmup_frac: float = 0.1
    patience: int = 20
    huber_delta: float = 1.0
    seed: int = 0

    # Filled in from the dataset manifest, not chosen.
    in_dim: int = 0
    sensors: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class DatasetContract:
    """The resolved column lists T7 persisted, kept in one place.

    Every consumer selects columns BY NAME from here. The split CSVs carry 287
    columns — meta, identifiers, `fault_*` and the labels sit alongside the 64
    features — so positional selection would quietly pull in the cheat.
    """

    def __init__(self, manifest, root=None):
        self.root = root
        self.raw = manifest
        self.feature_columns = list(manifest['feature_columns'])
        self.label_columns = list(manifest['label_columns'])
        self.mask_columns = list(manifest['mask_columns'])
        self.sensors = list(manifest['sensors'])
        self.input_dim = int(manifest['input_dim'])
        self.run_config = dict(manifest.get('run_config', {}))
        self.ekf_config = manifest.get('ekf_config')
        self.variant = manifest.get('variant')
        self._validate()

    def _validate(self):
        if self.input_dim != len(self.feature_columns):
            raise ValueError(
                f'manifest input_dim {self.input_dim} != '
                f'{len(self.feature_columns)} feature_columns — the width and '
                f'the resolved column list disagree')
        for group, expected in (('label_columns', self.label_columns),
                                ('mask_columns', self.mask_columns)):
            if len(expected) != len(self.sensors):
                raise ValueError(
                    f'{group} has {len(expected)} entries for '
                    f'{len(self.sensors)} sensors — one head per sensor (§3.1)')
        leaked = [c for c in self.feature_columns
                  if c in FORBIDDEN_FEATURE_NAMES
                  or c.startswith(FORBIDDEN_FEATURE_PREFIXES)]
        if leaked:
            raise ValueError(
                f'feature_columns contains columns §2.3 forbids as inputs: '
                f'{leaked}')

    @property
    def presence_columns(self):
        return [c for c in self.feature_columns if c.startswith('present_')]

    @classmethod
    def load(cls, dataset_dir):
        with open(os.path.join(dataset_dir, 'dataset_manifest.json')) as f:
            return cls(json.load(f), root=dataset_dir)
