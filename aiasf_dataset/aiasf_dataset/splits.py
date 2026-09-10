"""Run-level train/val/test assignment (RELIABILITY_MODEL_DESIGN.md §4.3,
PROJECT_PLAN.md §6).

WHY WHOLE RUNS. Consecutive ticks share ~95 % of their 4.0 s window (stride is
0.2 s), so a row-wise split puts near-identical windows on both sides of the
fence and reports a test score that is really a training score. The split unit
is `run_id` and nothing smaller — `scenario.json`'s first field exists for
this.

WHY UNSEEN CELLS. §6 asks for generalization to fault types and MAGNITUDES the
model has not seen, not merely to unseen time. So the test set is built from
designated `(fault_family, fault_magnitude_level)` cells plus the entire
compound-fault set, rather than by sampling runs at random.

The default policy holds out the **highest** magnitude of every swept family:
extrapolating past the largest fault seen in training is the harder and more
honest question, and it keeps every family represented in training at its lower
levels. Pass explicit cells to override.
"""

import json
import random

# Families with no magnitude sweep. They carry T10's false-positive
# measurement, so they are never held out wholesale — they are split like any
# other runs.
CLEAN_FAMILIES = ('clean',)


def default_heldout_cells(run_meta, clean_families=CLEAN_FAMILIES):
    """Highest swept magnitude of each faulted family, as (family, level)."""
    levels = {}
    for m in run_meta:
        if m.get('compound') or m['fault_family'] in clean_families:
            continue
        levels.setdefault(m['fault_family'], set()).add(
            int(m['fault_magnitude_level']))
    # A family with a single observed level cannot spare it: holding it out
    # would remove that fault type from training altogether, which is a
    # different experiment (unseen TYPE) than the one this default is for.
    return sorted((family, max(seen))
                  for family, seen in levels.items() if len(seen) >= 2)


def parse_cell(text):
    """'wheel_bias:3' -> ('wheel_bias', 3)."""
    family, _, level = text.rpartition(':')
    if not family or not level.strip().lstrip('-').isdigit():
        raise ValueError(
            f'held-out cell {text!r} must look like <fault_family>:<level>')
    return (family, int(level))


def assign_splits(run_meta, heldout_cells=None, val_fraction=0.2, seed=0,
                  clean_families=CLEAN_FAMILIES):
    """run metadata -> {'train': [...], 'val': [...], 'test': [...]} of run_ids.

    `run_meta` is one dict per run with at least `run_id`, `fault_family`,
    `fault_magnitude_level` and `compound`.
    """
    if heldout_cells is None:
        heldout_cells = default_heldout_cells(run_meta, clean_families)
    heldout = {(f, int(l)) for f, l in heldout_cells}

    test, remaining = [], []
    for m in run_meta:
        cell = (m['fault_family'], int(m['fault_magnitude_level']))
        if m.get('compound') or cell in heldout:
            test.append(m)
        else:
            remaining.append(m)

    # Val is drawn per family so the validation loss is not dominated by
    # whichever family happens to have the most runs, and so early stopping
    # (§4.3) sees the clean runs too.
    by_family = {}
    for m in remaining:
        by_family.setdefault(m['fault_family'], []).append(m['run_id'])

    rng = random.Random(seed)
    val = []
    for family in sorted(by_family):
        run_ids = sorted(by_family[family])
        if len(run_ids) < 2:
            continue  # a lone run stays in train; val is not worth the row
        k = max(1, int(round(val_fraction * len(run_ids))))
        k = min(k, len(run_ids) - 1)   # never empty a family out of train
        val.extend(rng.sample(run_ids, k))

    val_set = set(val)
    train = [m['run_id'] for m in remaining if m['run_id'] not in val_set]

    assignment = {
        'train': sorted(train),
        'val': sorted(val_set),
        'test': sorted(m['run_id'] for m in test),
        'heldout_cells': [list(c) for c in sorted(heldout)],
        'val_fraction': val_fraction,
        'seed': seed,
    }
    check_disjoint(assignment)
    return assignment


def check_disjoint(assignment):
    """Gate 5 of the T5 pilot, asserted rather than trusted."""
    train, val, test = (set(assignment['train']), set(assignment['val']),
                        set(assignment['test']))
    for a, b, names in ((train, test, 'train/test'), (train, val, 'train/val'),
                        (val, test, 'val/test')):
        overlap = a & b
        if overlap:
            raise AssertionError(
                f'{names} share {len(overlap)} run_id(s): {sorted(overlap)} — '
                f'consecutive ticks share ~95 % of their window, so this leaks')
    if not train:
        raise ValueError('empty train split — every run landed in val/test')
    return True


def save(assignment, path):
    with open(path, 'w') as f:
        json.dump(assignment, f, indent=2, sort_keys=True)


def load(path):
    with open(path) as f:
        return json.load(f)
