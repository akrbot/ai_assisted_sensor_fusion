"""Per-feature z-score, fitted on the TRAIN split only and frozen for
val/test and for deployment (RELIABILITY_MODEL_DESIGN.md §2.5).

Two properties are load-bearing and are pinned by tests:

  * `present_*` bits are **excluded** — they are already 0/1, and z-scoring
    them turns "this sensor was missing" into a value that depends on how
    often it was missing in the training set (§2.4).
  * `sigma == 0 -> 1.0`. A constant feature is common here (`*_gap_flag` is 0
    for every window of a healthy run), and dividing by its zero spread
    yields inf/NaN that silently poisons the first backward pass.

The stats are written next to the split as `standardization.json` because an
EKF running the trained model at inference has to apply the identical
transform; the split CSVs themselves stay in raw units so they remain
inspectable, and `data.py` (T8) applies the transform at load time.
"""

import json

import numpy as np

# Features that are already 0/1 indicators and must pass through untouched.
EXCLUDED_PREFIXES = ('present_',)


def _excluded(column):
    return column.startswith(EXCLUDED_PREFIXES)


def fit(df, feature_columns):
    """mu/sigma over `feature_columns` of `df` (the train split only)."""
    mean, std, passthrough = {}, {}, []
    for col in feature_columns:
        if _excluded(col):
            passthrough.append(col)
            continue
        values = np.asarray(df[col], dtype=float)
        mu = float(np.nanmean(values)) if values.size else 0.0
        sigma = float(np.nanstd(values)) if values.size else 1.0
        if not np.isfinite(mu):
            mu = 0.0
        # A constant column (sigma == 0) is normal, not a bug: gap/stuck flags
        # never move on a healthy run. Centre it and leave the scale alone.
        if not np.isfinite(sigma) or sigma == 0.0:
            sigma = 1.0
        mean[col] = mu
        std[col] = sigma
    return {'mean': mean, 'std': std, 'passthrough': passthrough}


def apply(df, stats, copy=True):
    """(x - mu) / sigma for every fitted column; `passthrough` untouched."""
    out = df.copy() if copy else df
    mean, std = stats['mean'], stats['std']
    for col, mu in mean.items():
        if col not in out.columns:
            raise KeyError(
                f'standardization was fitted with {col!r}, which this frame '
                f'does not have — the column list and the stats are out of sync')
        out[col] = (np.asarray(out[col], dtype=float) - mu) / std[col]
    return out


def save(stats, path):
    with open(path, 'w') as f:
        json.dump(stats, f, indent=2, sort_keys=True)


def load(path):
    with open(path) as f:
        return json.load(f)
