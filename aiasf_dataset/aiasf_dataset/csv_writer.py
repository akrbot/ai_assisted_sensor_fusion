"""Write one run's DataFrame to CSV plus a column-group manifest, so a later
training script can select columns programmatically instead of hardcoding
regexes (PROJECT_PLAN.md §10.2's feature/label/excluded distinctions)."""

import json

import pandas as pd


def classify_columns(columns: list) -> dict:
    groups = {
        'features': [],
        'labels': [],
        'diagnostic': [],
        'excluded_analysis_only': [],
        'fault_state': [],
        'identifiers': [],
    }
    for col in columns:
        if col in ('tick', 'stamp', 'sensor_id'):
            groups['identifiers'].append(col)
        elif (col.startswith('label_R_') or col.startswith('w_label_')
              or col.startswith('log_label_R_')):
            groups['labels'].append(col)
        elif col.startswith('diag_'):
            groups['diagnostic'].append(col)
        elif col.startswith('excluded_raw_cov_'):
            groups['excluded_analysis_only'].append(col)
        elif col.startswith('fault_'):
            groups['fault_state'].append(col)
        else:
            groups['features'].append(col)
    return groups


def write_run_csv(df: pd.DataFrame, out_path: str, run_config: dict = None) -> None:
    df.to_csv(out_path, index=False)
    manifest = classify_columns(list(df.columns))
    if run_config:
        # Export-time flags that change WHICH columns exist (e.g. Decision 2's
        # include_filter_internals) must travel with the CSV — a later
        # dataset assembler cannot otherwise tell a signal-only run apart
        # from a with-filter-internals run just by reading columns.
        manifest['run_config'] = run_config
    with open(f'{out_path}.manifest.json', 'w') as f:
        json.dump(manifest, f, indent=2)
