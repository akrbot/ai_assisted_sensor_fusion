"""Matrix expansion, against the shipped config files rather than fixtures —
a magnitude edited into an invalid parameter name should fail the test suite,
not the third hour of a collection run."""

import os

from aiasf_scenarios.matrix import expand, load_matrix, select

from ament_index_python.packages import get_package_share_directory

import pytest

import yaml


def _config(name):
    return os.path.join(
        get_package_share_directory('aiasf_scenarios'), 'config', name)


@pytest.fixture(scope='module')
def mvp():
    return load_matrix(_config('matrix_mvp.yaml'))


@pytest.fixture(scope='module')
def compound():
    return load_matrix(_config('matrix_compound_heldout.yaml'))


def test_mvp_matrix_size_is_in_the_planned_band(mvp):
    # PROJECT_PLAN.md §7A.4 asks for 40–60 runs; the plan's T4 table targets 54.
    assert len(mvp) == 54
    assert 40 <= len(mvp) <= 60


def test_compound_set_is_ten_runs_all_flagged_held_out(compound):
    assert len(compound) == 10
    # `compound` is the flag T7's split reads to hold the whole set out; a run
    # missing it would leak eval data into training.
    assert all(s.compound for s in compound)
    assert all(len(s.schedule) == 2 for s in compound)


def test_compound_onsets_are_staggered(compound):
    for spec in compound:
        first, second = spec.schedule
        assert second['t'] - first['t'] >= 30.0, spec.run_id


def test_every_run_has_a_unique_id(mvp, compound):
    ids = [s.run_id for s in mvp] + [s.run_id for s in compound]
    assert len(ids) == len(set(ids))


def test_clean_runs_inject_nothing_and_still_exist(mvp):
    clean = [s for s in mvp if s.fault_family == 'clean']
    assert len(clean) == 4
    assert all(s.schedule == [] for s in clean)
    # Two distinct seeds per motion — otherwise the pair is one run recorded
    # twice and the FPR estimate has no variance in it.
    for motion in ('straight', 'figure8'):
        seeds = {s.seed for s in clean if s.motion_pattern == motion}
        assert len(seeds) == 2


def test_every_faulted_run_actually_injects_something(mvp):
    for spec in mvp:
        if spec.fault_family == 'clean':
            continue
        assert spec.fault_params, f'{spec.run_id} injects nothing'


def test_intermittent_family_also_sets_the_failure_mode(mvp):
    # intermittent_drop_prob is inert unless failure_mode == 'intermittent'
    # (fault_web._disabled_state), so without extra_params this family would
    # record as six clean runs that the labels would call faulted.
    runs = [s for s in mvp if s.fault_family == 'imu_intermittent']
    assert runs
    for spec in runs:
        params = spec.schedule[0]['params']
        assert params['failure_mode'] == 'intermittent'
        assert params['intermittent_drop_prob'] > 0.0


def test_onset_leaves_a_clean_pre_fault_segment(mvp):
    for spec in mvp:
        for entry in spec.schedule:
            # ≥ the 5 s idle + the 4 s exporter window, with room to spare, so
            # every faulted run carries its own clean contrast segment.
            assert entry['t'] >= 20.0, spec.run_id
            assert entry['t'] < spec.duration_sec


def test_seeds_are_identity_derived_so_a_filtered_pilot_reuses_full_matrix_ids(mvp):
    """The T5 pilot must produce rows of the T6 matrix, not parallel ones.

    Seeds assigned by enumeration order would shift as soon as families are
    filtered, giving the pilot different run_ids — and T6 would then re-record
    all six bags instead of skipping them.
    """
    pilot = select(mvp, families=['wheel_bias', 'imu_gyro_bias'],
                   motions=['figure8'])
    assert len(pilot) == 6
    full_ids = {s.run_id for s in mvp}
    assert {s.run_id for s in pilot} <= full_ids

    # And re-expanding a matrix containing only those families is still stable.
    with open(_config('matrix_mvp.yaml')) as f:
        raw = yaml.safe_load(f)
    raw['families'] = [f for f in raw['families']
                       if f['name'] in ('wheel_bias', 'imu_gyro_bias')]
    raw['defaults']['motions'] = ['figure8']
    assert {s.run_id for s in expand(raw)} == {s.run_id for s in pilot}


def test_duplicate_rows_are_fatal():
    raw = {
        'defaults': {'motions': ['figure8']},
        'families': [
            {'name': 'dup', 'node': 'encoders', 'params': ['rear_left.bias'],
             'magnitudes': [0.1]},
            {'name': 'dup', 'node': 'encoders', 'params': ['rear_left.bias'],
             'magnitudes': [0.2]},
        ],
    }
    with pytest.raises(ValueError, match='duplicate run_id'):
        expand(raw)


def test_magnitude_levels_are_ordinal_from_one(mvp):
    bias = sorted((s for s in mvp
                   if s.fault_family == 'wheel_bias'
                   and s.motion_pattern == 'figure8'),
                  key=lambda s: s.fault_magnitude_level)
    assert [s.fault_magnitude_level for s in bias] == [1, 2, 3]
    values = [s.fault_params['encoders.rear_left.bias'] for s in bias]
    assert values == sorted(values), 'level order must track magnitude order'
