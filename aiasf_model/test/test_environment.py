"""The venv isolation guard — MVP_EXECUTION_PLAN.md T8.

The whole point of running this package from its own venv is that torch needs
numpy>=1.22 while the ROS workspace runs on 1.21.5. Sourcing the workspace
exports PYTHONPATH, and venv does NOT override it — the ROS entries land
*ahead* of the venv's own site-packages, silently shadowing the numpy torch was
built against. That failure surfaces as an opaque ImportError deep inside
torch, so it is caught at the entry point instead.
"""

import sys

import pytest

from aiasf_model import check_environment


def test_clean_environment_passes():
    assert check_environment() == []


def test_ros_path_ahead_of_the_venv_is_rejected(monkeypatch):
    monkeypatch.setattr(
        sys, 'path', ['/opt/ros/humble/lib/python3.10/site-packages'] + sys.path)
    with pytest.raises(RuntimeError, match='precede this venv'):
        check_environment()


def test_the_error_says_how_to_fix_it(monkeypatch):
    monkeypatch.setattr(
        sys, 'path', ['/opt/ros/humble/lib/python3.10/site-packages'] + sys.path)
    with pytest.raises(RuntimeError, match='env -u PYTHONPATH'):
        check_environment()


def test_reporting_mode_does_not_raise(monkeypatch):
    monkeypatch.setattr(
        sys, 'path', ['/opt/ros/humble/lib/python3.10/site-packages'] + sys.path)
    assert check_environment(raise_on_shadow=False) == [
        '/opt/ros/humble/lib/python3.10/site-packages']
