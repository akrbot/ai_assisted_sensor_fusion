"""Parse the /fault_state topic (husky_sensor_sim/husky_sensor_sim/fault_web.py)
into flat, ZOH-resamplable per-tick columns.

/fault_state carries fault_web.FaultWebNode.snapshot()'s JSON, published at
5 Hz: {injector_key: {'online': bool, 'params': {name: {'value', 'active',
'disabled', 'reason'}}}}. These columns are for evaluation/stratification
only — never a training feature (PROJECT_PLAN.md §2.2/§10.1).
"""

import json

import numpy as np


def parse_fault_state_messages(messages: list) -> dict:
    """[(stamp, std_msgs/String), ...] -> {stamp, 'fault_<key>_<param>': [...]}

    Column values are the raw parameter value (float/bool/str as published);
    a companion '<col>__active' column carries the schema's own boolean
    "is this fault currently doing anything" flag.
    """
    stamps = []
    rows = []  # list of {colname: value}
    columns = set()

    for stamp, msg in messages:
        try:
            snap = json.loads(msg.data)
        except (json.JSONDecodeError, AttributeError):
            continue
        row = {}
        for key, entry in snap.items():
            for name, info in entry.get('params', {}).items():
                col = f'fault_{key}_{name}'
                row[col] = info.get('value')
                row[f'{col}__active'] = bool(info.get('active'))
                columns.add(col)
                columns.add(f'{col}__active')
        stamps.append(stamp)
        rows.append(row)

    columns = sorted(columns)
    out = {'stamps': np.array(stamps, dtype=float)}
    for col in columns:
        # bool/str columns are kept as an object array; ZOH-resampling on
        # these uses the same searchsorted-by-stamp index as numeric columns
        # (see feature_extraction.zoh_resample's `idx`), applied by the
        # caller — this module only reshapes, it doesn't resample.
        out[col] = np.array([r.get(col, np.nan) for r in rows], dtype=object)
    return out


def missing_fault_state_columns(prefix: str = 'fault_') -> dict:
    """Fallback for bags recorded before /fault_state existed: the run is
    still usable for feature/label training, just not fault-stratified eval.
    Caller fills these with NaN for every output row."""
    return {'stamps': np.array([], dtype=float)}
