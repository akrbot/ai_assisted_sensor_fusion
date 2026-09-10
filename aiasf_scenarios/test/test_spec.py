"""Spec validation catches the failures that are otherwise silent at runtime:
a misspelled parameter, a wrong type, an onset that never fires."""

from aiasf_scenarios.spec import ScenarioSpec, coerce_value, validate_schedule

import pytest


def _base(**over):
    data = {
        'run_id': 'r1', 'motion_pattern': 'figure8', 'duration_sec': 150.0,
        'schedule': [{'t': 40.0, 'node': 'encoders',
                      'params': {'rear_left.bias': 0.15}}],
    }
    data.update(over)
    return data


def test_valid_spec_round_trips():
    spec = ScenarioSpec(_base(fault_family='wheel_bias',
                              fault_magnitude_level=2, seed=1234))
    assert spec.fault_params == {'encoders.rear_left.bias': 0.15}
    assert spec.to_dict()['seed'] == 1234


def test_unknown_parameter_is_rejected():
    # SetParameters on an undeclared name returns successful=False in a
    # response nobody awaits — the run would look healthy and contain no fault.
    with pytest.raises(ValueError, match='no such parameter'):
        validate_schedule([{'t': 1.0, 'node': 'encoders',
                            'params': {'rear_left.blas': 0.1}}])


def test_unknown_node_is_rejected():
    with pytest.raises(ValueError, match='unknown node'):
        validate_schedule([{'t': 1.0, 'node': 'lidar', 'params': {'x': 1}}])


def test_int_magnitude_is_coerced_to_the_declared_float():
    # YAML yields int 1 where the injector declared 1.0, and rcl rejects an
    # INTEGER assignment to a DOUBLE parameter.
    value = coerce_value('encoders', 'rear_left.scale', 1)
    assert isinstance(value, float) and value == 1.0


def test_enum_values_are_checked_against_the_schema():
    assert coerce_value('encoders', 'rear_left.failure_mode', 'stuck') == 'stuck'
    with pytest.raises(ValueError, match='is not one of'):
        coerce_value('encoders', 'rear_left.failure_mode', 'melted')


def test_onset_at_or_after_duration_is_rejected():
    with pytest.raises(ValueError, match='would never fire'):
        ScenarioSpec(_base(schedule=[{'t': 150.0, 'node': 'encoders',
                                      'params': {'rear_left.bias': 0.1}}]))


def test_schedule_is_sorted_by_onset():
    spec = ScenarioSpec(_base(schedule=[
        {'t': 90.0, 'node': 'imu', 'params': {'gyro_z.bias': 0.01}},
        {'t': 40.0, 'node': 'encoders', 'params': {'rear_left.bias': 0.1}},
    ]))
    assert [e['t'] for e in spec.schedule] == [40.0, 90.0]


def test_unknown_motion_pattern_is_rejected():
    with pytest.raises(ValueError, match='motion_pattern'):
        ScenarioSpec(_base(motion_pattern='spiral'))


def test_empty_schedule_is_a_valid_clean_run():
    spec = ScenarioSpec(_base(schedule=[], fault_family='clean'))
    assert spec.schedule == [] and spec.fault_params == {}
