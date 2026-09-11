"""Load T7's assembled split into standardized `(x, y, mask)` tensors.

RELIABILITY_MODEL_DESIGN.md §2.5: the mu/sigma were fitted on the TRAIN split
only and frozen for val/test and for deployment. They are applied here at load
time because the split CSVs stay in raw units so they remain inspectable.

The transform mirrors `aiasf_dataset/aiasf_dataset/standardize.py:52` exactly —
iterate the fitted `mean` dict — so `passthrough` columns (`present_*`) are
left untouched *by construction* rather than by a second rule here that could
drift out of sync with the assembler's.
"""

import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

from .config import META_COLUMNS, DatasetContract

SPLITS = ('train', 'val', 'test')


def load_standardization(dataset_dir):
    with open(os.path.join(dataset_dir, 'standardization.json')) as f:
        return json.load(f)


def apply_standardization(frame, stats):
    """(x - mu) / sigma for every fitted column; `passthrough` untouched.

    Deliberately iterates `stats['mean']` rather than re-deriving which columns
    are excluded. `present_*` bits are already 0/1, and z-scoring them would
    turn "this sensor was missing" into a value that depends on how often it
    was missing in the training set (§2.4).
    """
    out = frame.copy()
    mean, std = stats['mean'], stats['std']
    for col, mu in mean.items():
        if col not in out.columns:
            raise KeyError(
                f'standardization was fitted with {col!r}, which this split '
                f'does not have — the column list and the stats are out of sync')
        sigma = std[col]
        out[col] = (np.asarray(out[col], dtype=float) - mu) / sigma
    return out


class SplitTensors:
    """One split's tensors plus the metadata needed to interpret them."""

    def __init__(self, name, x, y, mask, meta, contract):
        self.name = name
        self.x = x
        self.y = y
        self.mask = mask
        self.meta = meta
        self.contract = contract

    def __len__(self):
        return self.x.shape[0]

    def dataset(self):
        return TensorDataset(self.x, self.y, self.mask)

    def label_coverage(self):
        """Fraction of usable labels per head — how much of the split the loss
        actually sees. 1.0 everywhere means the masked path is untested here."""
        return self.mask.mean(dim=0).tolist()


def load_split(dataset_dir, split, contract=None, stats=None, fmt='csv'):
    contract = contract or DatasetContract.load(dataset_dir)
    stats = stats if stats is not None else load_standardization(dataset_dir)

    path = os.path.join(dataset_dir, f'{split}.{fmt}')
    frame = pd.read_parquet(path) if fmt == 'parquet' else pd.read_csv(path)

    missing = [c for c in contract.feature_columns if c not in frame.columns]
    if missing:
        raise KeyError(f'{split}.{fmt} is missing {len(missing)} feature '
                       f'column(s) named by the manifest: {missing[:5]}')

    frame = apply_standardization(frame, stats)

    # Select BY NAME. The split CSVs carry ~287 columns; positional slicing
    # would pull in `fault_*` and the labels themselves (§2.3).
    features = frame[contract.feature_columns].to_numpy(dtype=np.float64)
    labels = frame[contract.label_columns].to_numpy(dtype=np.float64)
    mask = frame[contract.mask_columns].to_numpy(dtype=np.float64)

    if not np.isfinite(features).all():
        bad = np.argwhere(~np.isfinite(features))
        col = contract.feature_columns[int(bad[0][1])]
        raise ValueError(
            f'{split}: {len(bad)} non-finite feature cell(s), first in column '
            f'{col!r}. The assembler zero-fills absent sensors (§2.4), so this '
            f'is a pipeline bug, not missing data.')

    # THE TRAP. A NaN label paired with mask 0 still poisons autograd: 0 * NaN
    # is NaN, not 0, so masking alone does not neutralize it. Substitute before
    # the tensor is ever built.
    mask = np.where(np.isfinite(labels), mask, 0.0)
    labels = np.nan_to_num(labels, nan=0.0, posinf=0.0, neginf=0.0)

    meta_cols = [c for c in META_COLUMNS if c in frame.columns]
    meta = frame[meta_cols].copy() if meta_cols else pd.DataFrame(index=frame.index)

    return SplitTensors(
        name=split,
        x=torch.tensor(features, dtype=torch.float32),
        y=torch.tensor(labels, dtype=torch.float32),
        mask=torch.tensor(mask, dtype=torch.float32),
        meta=meta,
        contract=contract,
    )


def load_all(dataset_dir, splits=SPLITS, fmt='csv'):
    contract = DatasetContract.load(dataset_dir)
    stats = load_standardization(dataset_dir)
    return contract, {
        s: load_split(dataset_dir, s, contract=contract, stats=stats, fmt=fmt)
        for s in splits
    }
