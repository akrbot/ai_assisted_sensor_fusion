"""Expand a matrix YAML into concrete per-run scenario specs.

The matrix file declares families, not runs: a fault family is one parameter
(or a set of parameters moved together) swept over a list of magnitudes, and
every family is crossed with every motion pattern. Writing out ~54 runs by hand
would make the held-out cells in T7's split a matter of reading a long list
correctly.

SEEDS ARE DERIVED FROM RUN IDENTITY, NOT FROM POSITION. A seed handed out by
enumeration order would change the moment a family is added, reordered, or
filtered out -- so the T5 pilot (a filtered subset) would produce different
run_ids than the same rows in the T6 full matrix, and T6 could not skip the
bags the pilot already recorded. A CRC of the run key is stable across
processes and Python versions in a way `hash()` is not.
"""

import os
import zlib

import yaml

from .spec import ScenarioSpec

DEFAULTS = {
    'duration_sec': 150.0,
    # Onset at 40 s leaves ~35 s of clean data after the 5 s idle and the 4 s
    # window fill: a false-positive measurement window and a clean/faulted
    # contrast WITHIN each run, not just across runs.
    'onset_sec': 40.0,
    'world_file': 'empty.world',
    'motions': ['straight', 'figure8'],
    'seed_base': 1000,
    'seed_span': 100000,
}


def _seed_for(key, seed_base, seed_span):
    return seed_base + zlib.crc32(key.encode()) % seed_span


def _make_spec(family, level, motion, schedule, defaults, compound=False):
    key = f'{family}__L{level}__{motion}'
    seed = _seed_for(key, defaults['seed_base'], defaults['seed_span'])
    return ScenarioSpec({
        'run_id': f'{key}__s{seed}',
        'motion_pattern': motion,
        'duration_sec': defaults['duration_sec'],
        'world_file': defaults['world_file'],
        'fault_family': family,
        'fault_magnitude_level': level,
        'compound': compound,
        'seed': seed,
        'schedule': schedule,
    })


def _family_runs(entry, defaults):
    """One family -> its runs, crossed with every motion pattern."""
    name = entry['name']
    motions = entry.get('motions', defaults['motions'])
    onset = float(entry.get('onset_sec', defaults['onset_sec']))

    if entry.get('kind') == 'clean':
        # A clean family has no magnitudes to sweep, so `repeats` stands in:
        # distinct runs differing only by seed. These carry the false-positive
        # measurement in T10 and must not be dropped as "boring".
        return [_make_spec(name, level, motion, [], defaults)
                for level in range(int(entry.get('repeats', 2)))
                for motion in motions]

    node = entry['node']
    params = entry['params']
    # Applied alongside every magnitude. imu intermittent needs this: a
    # non-zero intermittent_drop_prob does nothing unless failure_mode is
    # 'intermittent' (fault_web._disabled_state), so without it the whole
    # family would silently record as clean.
    extra = entry.get('extra_params', {})

    runs = []
    for i, magnitude in enumerate(entry['magnitudes'], start=1):
        stage_params = dict(extra)
        stage_params.update({p: magnitude for p in params})
        schedule = [{'t': onset, 'node': node, 'params': stage_params}]
        for motion in motions:
            runs.append(_make_spec(name, i, motion, schedule, defaults))
    return runs


def _compound_runs(entry, defaults):
    """A held-out compound run: two faults, staggered so it is not degenerate."""
    name = entry['name']
    motions = entry.get('motions', defaults['motions'])
    level = int(entry.get('level', 0))
    return [_make_spec(name, level, motion, entry['stages'], defaults,
                       compound=True)
            for motion in motions]


def expand(matrix):
    """matrix dict -> [ScenarioSpec], validated. Duplicate run_ids are fatal."""
    defaults = dict(DEFAULTS)
    defaults.update(matrix.get('defaults', {}))

    specs = []
    for entry in matrix.get('families', []):
        specs.extend(_family_runs(entry, defaults))
    for entry in matrix.get('compound', []):
        specs.extend(_compound_runs(entry, defaults))

    seen = {}
    for spec in specs:
        if spec.run_id in seen:
            raise ValueError(
                f'duplicate run_id {spec.run_id!r} -- two matrix rows would '
                f'write the same bag directory')
        seen[spec.run_id] = spec
    return specs


def load_matrix(path):
    with open(os.path.expanduser(path)) as f:
        return expand(yaml.safe_load(f))


def select(specs, families=None, motions=None, levels=None, limit=None):
    """Filter expanded runs. Used for the T5 pilot.

    Filtering rather than maintaining a separate pilot file keeps one source of
    truth for magnitudes, and -- because seeds are identity-derived -- the
    pilot's bags are literally rows of the full matrix, so T6 skips them.
    """
    out = list(specs)
    if families:
        out = [s for s in out if s.fault_family in set(families)]
    if motions:
        out = [s for s in out if s.motion_pattern in set(motions)]
    if levels:
        wanted = {int(x) for x in levels}
        out = [s for s in out if s.fault_magnitude_level in wanted]
    if limit is not None:
        out = out[:limit]
    return out
