"""Split discipline: whole runs, unseen magnitudes, and no leakage
(RELIABILITY_MODEL_DESIGN.md §4.3)."""

from aiasf_dataset import splits

import pytest


def _meta(family, level, motion, compound=False):
    run_id = f'{family}__L{level}__{motion}'
    return {'run_id': run_id, 'fault_family': family,
            'fault_magnitude_level': level, 'motion_pattern': motion,
            'compound': compound}


def _matrix():
    runs = [_meta('clean', level, motion)
            for level in (0, 1) for motion in ('straight', 'figure8')]
    for family in ('wheel_bias', 'imu_gyro_bias'):
        for level in (1, 2, 3):
            for motion in ('straight', 'figure8'):
                runs.append(_meta(family, level, motion))
    runs.append(_meta('compound_wheel_imu', 0, 'straight', compound=True))
    return runs


def test_default_holds_out_the_highest_magnitude_of_each_family():
    cells = splits.default_heldout_cells(_matrix())
    assert cells == [('imu_gyro_bias', 3), ('wheel_bias', 3)]


def test_clean_runs_are_never_a_held_out_cell():
    # They carry T10's false-positive measurement; holding them out wholesale
    # would leave the model no example of "nothing is wrong".
    assert all(f != 'clean' for f, _ in splits.default_heldout_cells(_matrix()))


def test_a_family_with_one_level_is_not_held_out():
    runs = [_meta('wheel_stuck', 1, 'straight'), _meta('wheel_stuck', 1, 'figure8')]
    assert splits.default_heldout_cells(runs) == []


def test_test_split_is_the_heldout_cells_plus_every_compound_run():
    assignment = splits.assign_splits(_matrix())
    test = set(assignment['test'])
    assert 'compound_wheel_imu__L0__straight' in test
    assert {'wheel_bias__L3__straight', 'wheel_bias__L3__figure8',
            'imu_gyro_bias__L3__straight', 'imu_gyro_bias__L3__figure8'} <= test
    assert not any(r.startswith('wheel_bias__L1') for r in test)


def test_no_run_id_appears_in_two_splits():
    """Pilot gate 5. Consecutive ticks share ~95 % of their window, so an
    overlapping run_id makes the test score a training score."""
    assignment = splits.assign_splits(_matrix())
    train, val, test = (set(assignment[k]) for k in ('train', 'val', 'test'))
    assert train & test == set()
    assert train & val == set()
    assert val & test == set()
    assert len(train) + len(val) + len(test) == len(_matrix())


def test_check_disjoint_catches_a_leak():
    with pytest.raises(AssertionError):
        splits.check_disjoint({'train': ['a', 'b'], 'val': [], 'test': ['b']})


def test_assignment_is_deterministic_for_a_seed():
    a = splits.assign_splits(_matrix(), seed=7)
    b = splits.assign_splits(_matrix(), seed=7)
    assert a == b
    assert splits.assign_splits(_matrix(), seed=8)['val'] != []


def test_every_family_keeps_at_least_one_training_run():
    assignment = splits.assign_splits(_matrix(), val_fraction=0.9)
    train_families = {r.split('__')[0] for r in assignment['train']}
    assert 'clean' in train_families
    assert 'wheel_bias' in train_families


def test_explicit_cells_override_the_default():
    assignment = splits.assign_splits(_matrix(),
                                      heldout_cells=[('wheel_bias', 1)])
    assert 'wheel_bias__L1__straight' in assignment['test']
    assert 'wheel_bias__L3__straight' not in assignment['test']


def test_parse_cell():
    assert splits.parse_cell('wheel_bias:3') == ('wheel_bias', 3)
    with pytest.raises(ValueError):
        splits.parse_cell('wheel_bias')
