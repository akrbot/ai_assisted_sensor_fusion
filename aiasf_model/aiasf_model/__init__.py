"""Reliability MLP baseline (RELIABILITY_MODEL_DESIGN.md, MVP_EXECUTION_PLAN.md T8).

Predicts `log R_hat` per sensor from a 4.0 s window of sensor behaviour, so the
EKF can scale that sensor's measurement noise before fusing it.

Runs from its own venv. `check_environment` exists because sourcing the ROS
workspace puts `/opt/ros/humble/...` on PYTHONPATH *ahead* of this venv's
site-packages, which would silently shadow the torch-compatible numpy with the
workspace's 1.21.5 — the exact breakage the separate venv exists to prevent.
"""

import sys

__version__ = '0.0.1'


def check_environment(raise_on_shadow=True):
    """Fail loudly if a ROS PYTHONPATH entry precedes this venv on sys.path.

    Returns the offending prefixes. Cheap enough to call from every entry
    point, and the failure it catches is otherwise a confusing ImportError
    deep inside torch.
    """
    venv = [p for p in sys.path if 'aiasf_model/.venv' in p or
            (sys.prefix and p.startswith(sys.prefix) and 'site-packages' in p)]
    if not venv:
        return []
    first_venv = min(sys.path.index(p) for p in venv)
    shadowing = [p for p in sys.path[:first_venv] if p.startswith('/opt/ros')]
    if shadowing and raise_on_shadow:
        raise RuntimeError(
            'ROS site-packages precede this venv on sys.path:\n  '
            + '\n  '.join(shadowing)
            + '\n\nA sourced ROS workspace exports PYTHONPATH, which venv does '
              'not override. Re-run with it stripped:\n'
              '    env -u PYTHONPATH .venv/bin/python -m aiasf_model.train ...')
    return shadowing
