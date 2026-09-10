#!/usr/bin/env python3
"""One scenario, start to finalized bag to exported CSV, with no manual step.

Sequence (MVP_EXECUTION_PLAN.md T3):

  1. launch the sim headless with the run's seed and world
  2. launch fault_web -- REQUIRED, not optional: it is the only publisher of
     /fault_state in the repo, and without it every bag lands with an empty
     fault_state group, exactly like run001
  3. block on the readiness gates (clock, injector services, model_states)
  4. start `ros2 bag record --use-sim-time`, and wait until it has subscribed
  5. run scenario_driver with the spec; wait for it to exit
  6. SIGINT the recorder FIRST and let it finalize, then tear down the launches
     and confirm gzserver/gzclient are actually gone
  7. write scenario.json, then export the bag to CSV

Step 6's ordering is not cosmetic: killing the launches first takes /clock away
from the recorder mid-write, and rosbag2 needs a clean SIGINT to write
metadata.yaml. A bag without metadata.yaml is unreadable.

  ros2 run aiasf_scenarios run_scenario --spec run.json --bag-root ~/bags
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time

import yaml
from ament_index_python.packages import get_package_share_directory

from .readiness import wait_for_recorder, wait_for_stack
from .spec import dump_spec, load_spec

# Scope decision (plan 3): /odometry/gps_noisy is ALWAYS recorded even though
# the MVP injects wheel+IMU faults only, so every bag stays exportable under
# both ekf_local.yaml (64-dim) and ekf_global.yaml (95-dim). One extra topic
# now avoids a full re-collection if Phase 4 wants GPS.
RECORD_TOPICS = (
    '/gazebo/model_states',
    '/wheel/odom_noisy',
    '/imu/data_noisy',
    '/odometry/gps_noisy',
    '/fault_state',
)

DEFAULT_BAG_ROOT = '~/bags'
DEFAULT_DATASET_ROOT = '~/datasets'

# Decision 2 (with/without EKF innovation features) x local/global EKF config.
# T9 trains all four variants; exporting here costs CPU only and saves a
# second pass over 54 bags.
EXPORT_EKFS = ('ekf_local', 'ekf_global')

LAUNCH_SETTLE_SEC = 120.0     # budget for Gazebo to load a world and spawn
RECORDER_WAIT_SEC = 30.0
RECORDER_FINALIZE_SEC = 60.0  # rosbag2 flushing the last chunk + metadata
LAUNCH_SHUTDOWN_SEC = 30.0
GAZEBO_GONE_SEC = 20.0


def _log(msg):
    print(msg, flush=True)


# A directory is this project's repo if it is a git checkout containing the
# package. Used to disambiguate when a ROS workspace has several repos in src/.
REPO_MARKER = 'aiasf_scenarios'


def _is_repo(path):
    return (os.path.isdir(os.path.join(path, '.git'))
            and os.path.isdir(os.path.join(path, REPO_MARKER)))


def find_repo(start=None):
    """Locate the source checkout, for scenario.json's reproducibility record.

    Not derived from __file__: this module runs from the colcon *install* tree,
    which is not under version control. Nor from cwd alone -- the natural place
    to launch a matrix from is the workspace root, and the repo sits BELOW that
    at src/<repo>, so walking up from cwd never reaches it.

    So: walk up looking for the checkout, and at each level also check that
    level's src/ children, which is where a ROS workspace keeps them.
    """
    for anchor in (start or os.getcwd(), os.path.abspath(__file__)):
        path = anchor if os.path.isdir(anchor) else os.path.dirname(anchor)
        while True:
            if _is_repo(path):
                return path
            src = os.path.join(path, 'src')
            if os.path.isdir(src):
                for entry in sorted(os.listdir(src)):
                    candidate = os.path.join(src, entry)
                    if _is_repo(candidate):
                        return candidate
            parent = os.path.dirname(path)
            if parent == path:
                break
            path = parent
    return None


def git_sha(repo_dir=None):
    """Short SHA of the tree that produced the run, for scenario.json."""
    repo_dir = repo_dir or find_repo()
    if repo_dir is None:
        return None
    try:
        out = subprocess.run(
            ['git', '-C', repo_dir, 'rev-parse', '--short', 'HEAD'],
            capture_output=True, text=True, timeout=10)
        sha = out.stdout.strip()
        if out.returncode != 0 or not sha:
            return None
        dirty = subprocess.run(
            ['git', '-C', repo_dir, 'status', '--porcelain'],
            capture_output=True, text=True, timeout=10).stdout.strip()
        return f'{sha}-dirty' if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return None


# -- process handling ------------------------------------------------------
class Managed:
    """A child process in its own process group, with its output on disk.

    `start_new_session=True` is what makes `killpg` safe and correct here: a
    `ros2 launch` spawns a tree (gzserver, gzclient, spawn_entity, every node),
    and signalling only the launch pid regularly leaves gzserver orphaned and
    holding the sim port for the next run.
    """

    def __init__(self, name, cmd, log_path):
        self.name = name
        self.cmd = cmd
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path) or '.', exist_ok=True)
        self._log_file = open(log_path, 'wb')
        _log(f'  start {name}: {" ".join(cmd)}')
        self.proc = subprocess.Popen(
            cmd, stdout=self._log_file, stderr=subprocess.STDOUT,
            start_new_session=True)

    @property
    def pgid(self):
        try:
            return os.getpgid(self.proc.pid)
        except ProcessLookupError:
            return None

    def signal_group(self, sig):
        pgid = self.pgid
        if pgid is None:
            return False
        try:
            os.killpg(pgid, sig)
            return True
        except ProcessLookupError:
            return False

    def stop(self, grace_sec):
        """SIGINT the group, escalating to SIGTERM then SIGKILL on timeout."""
        if self.proc.poll() is not None:
            self._close()
            return self.proc.returncode

        for sig, budget in ((signal.SIGINT, grace_sec),
                            (signal.SIGTERM, 10.0),
                            (signal.SIGKILL, 5.0)):
            if not self.signal_group(sig):
                break
            try:
                self.proc.wait(timeout=budget)
                break
            except subprocess.TimeoutExpired:
                _log(f'  {self.name}: still alive after {sig.name}, escalating')
        self._close()
        return self.proc.returncode

    def _close(self):
        if not self._log_file.closed:
            self._log_file.close()


GAZEBO_PROCESS_NAMES = ('gzserver', 'gzclient')


def gazebo_survivors():
    """PIDs of any gzserver/gzclient still running.

    Checked between runs because a surviving gzserver does not fail the next
    launch loudly -- it fails it slowly, by holding the world while the new
    one never reaches the readiness gate.

    Matched on the executable name (`pgrep -x`), never on the full command
    line: `pgrep -f gz(server|client)` also matches any shell, editor or log
    tail whose arguments happen to mention gzserver -- including the process
    that invoked this runner. These PIDs get SIGKILLed, so a false positive
    here kills a bystander.
    """
    pids = set()
    for name in GAZEBO_PROCESS_NAMES:
        try:
            out = subprocess.run(['pgrep', '-x', name],
                                 capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        pids.update(int(p) for p in out.stdout.split() if p.strip().isdigit())
    pids.discard(os.getpid())
    return sorted(pids)


def ensure_gazebo_gone(force=True, timeout_sec=GAZEBO_GONE_SEC):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if not gazebo_survivors():
            return True, 'gazebo gone'
        time.sleep(1.0)

    survivors = gazebo_survivors()
    if not survivors:
        return True, 'gazebo gone'
    if not force:
        return False, f'gazebo still running: {survivors}'

    _log(f'  gazebo survived teardown ({survivors}) -- SIGKILL')
    for pid in survivors:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(2.0)
    survivors = gazebo_survivors()
    if survivors:
        return False, f'gazebo unkillable: {survivors}'
    return True, 'gazebo killed'


# -- bag inspection --------------------------------------------------------
def bag_message_counts(bagdir):
    """{topic: count} from the bag's own metadata.yaml.

    Read from metadata instead of parsing `ros2 bag info` output, which is
    formatted for humans and has changed shape between distros. Its absence is
    itself the signal that the recorder never finalized.
    """
    meta_path = os.path.join(bagdir, 'metadata.yaml')
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        meta = yaml.safe_load(f)
    info = meta.get('rosbag2_bagfile_information', {})
    return {entry['topic_metadata']['name']: int(entry['message_count'])
            for entry in info.get('topics_with_message_count', [])}


def check_bag(bagdir, topics=RECORD_TOPICS):
    counts = bag_message_counts(bagdir)
    if counts is None:
        return False, 'no metadata.yaml -- the recorder never finalized', {}
    empty = [t for t in topics if counts.get(t, 0) == 0]
    if empty:
        return False, f'topics recorded with zero messages: {empty}', counts
    return True, 'all topics non-empty', counts


# -- export ----------------------------------------------------------------
def ekf_config_path(name):
    return os.path.join(
        get_package_share_directory('kalmanfilters'), 'config', f'{name}.yaml')


def r_base_model_for(ekf, dataset_root):
    """Path to the motion-conditioned R_base model for one EKF config, if fitted.

    Labels normalized by a per-category CONSTANT encode how hard the robot is
    turning rather than sensor health (MVP_EXECUTION_PLAN.md 5.1), so the
    conditioned model is used whenever one has been fitted. Absent, the export
    falls back to the constants and says so.
    """
    path = os.path.join(os.path.expanduser(dataset_root),
                        f'r_base_model__{ekf}.json')
    return path if os.path.exists(path) else None


def export_bag(bagdir, run_id, dataset_root, ekfs=EXPORT_EKFS,
               variants=(True, False), timeout_sec=1800):
    """Export the bag once per (ekf config, filter-internals) combination.

    Decision 2 keeps a with- and without-innovation-features variant of every
    run; T9 additionally trains against both the local and global EKF column
    sets. Doing all of them here means T6 is genuinely one command.
    """
    dataset_root = os.path.expanduser(dataset_root)
    os.makedirs(dataset_root, exist_ok=True)
    results = []
    for ekf in ekfs:
        model_path = r_base_model_for(ekf, dataset_root)
        if model_path is None:
            _log(f'  NOTE: no r_base_model__{ekf}.json — labels will use the '
                 f'per-category constants (see MVP_EXECUTION_PLAN.md §5.1)')
        for include in variants:
            tag = 'int' if include else 'noint'
            out_csv = os.path.join(dataset_root, f'{run_id}__{ekf}__{tag}.csv')
            cmd = [
                'ros2', 'run', 'aiasf_dataset', 'export_bag_to_csv',
                '--bag', bagdir,
                '--out', out_csv,
                '--ekf-config', ekf_config_path(ekf),
                '--include-filter-internals' if include
                else '--no-include-filter-internals',
            ]
            if model_path:
                cmd += ['--r-base-model', model_path]
            _log(f'  export {ekf}/{tag} -> {out_csv}')
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=timeout_sec)
            ok = proc.returncode == 0 and os.path.exists(out_csv)
            if not ok:
                _log(f'  export FAILED ({ekf}/{tag}): '
                     f'{proc.stderr.strip()[-500:]}')
            results.append({'ekf': ekf, 'include_filter_internals': include,
                            'csv': out_csv, 'ok': ok,
                            'r_base_model': model_path})
    return results


# -- the run ---------------------------------------------------------------
def write_scenario_json(bagdir, spec, applied, counts, extra):
    """The contract with T7 (plan 4.3).

    `applied_schedule` is the reference for detection latency -- the
    fault_*__active CSV columns are quantized to ~1 s by fault_web's 1 Hz poll
    and 5 Hz publish, which is fine for stratification and too coarse for
    latency.
    """
    payload = dict(spec.to_dict())
    payload.update({
        'applied_schedule': applied.get('applied_schedule', []),
        'sim_t0': applied.get('sim_t0'),
        'bag_message_counts': counts,
        'git_sha': git_sha(),
        'record_topics': list(RECORD_TOPICS),
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    })
    payload.update(extra)
    path = os.path.join(bagdir, 'scenario.json')
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    return path


def run_one(spec, bag_root=DEFAULT_BAG_ROOT, dataset_root=DEFAULT_DATASET_ROOT,
            do_export=True, force_kill_gazebo=True, skip_existing=True,
            log_root=None):
    """Execute one scenario. Returns a result dict; never raises for a run
    failure, so `run_matrix` can carry on through a bad row."""
    bag_root = os.path.expanduser(bag_root)
    bagdir = os.path.join(bag_root, spec.run_id)
    log_dir = os.path.join(os.path.expanduser(log_root or bag_root),
                           '_logs', spec.run_id)
    result = {'run_id': spec.run_id, 'bagdir': bagdir, 'ok': False,
              'reason': None, 'exports': [], 'skipped': False}

    if skip_existing and os.path.exists(os.path.join(bagdir, 'metadata.yaml')):
        result.update(ok=True, skipped=True, reason='bag already exists')
        _log(f'[{spec.run_id}] skip -- bag already exists')
        return result

    if os.path.exists(bagdir):
        # A previous attempt died before finalizing. rosbag2 refuses to write
        # into an existing directory, so the retry would fail on argument
        # parsing rather than on anything informative.
        stamp = time.strftime('%Y%m%d-%H%M%S')
        os.rename(bagdir, f'{bagdir}.partial-{stamp}')
        _log(f'[{spec.run_id}] moved unfinalized bag aside -> '
             f'{os.path.basename(bagdir)}.partial-{stamp}')

    os.makedirs(bag_root, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    spec_path = dump_spec(spec, os.path.join(log_dir, 'spec.json'))
    applied_path = os.path.join(log_dir, 'applied.json')

    _log(f'[{spec.run_id}] {spec.motion_pattern} / {spec.fault_family} '
         f'L{spec.fault_magnitude_level} / seed {spec.seed} / '
         f'{spec.duration_sec:.0f}s')
    started = time.monotonic()

    sim = fault_web = recorder = None
    try:
        sim = Managed('sim', [
            'ros2', 'launch', 'husky_bringup', 'sim_custom_ekf.launch.py',
            f'world_file:={spec.world_file}',
            f'seed:={spec.seed}',
            'gui:=false',
        ], os.path.join(log_dir, 'sim.log'))

        fault_web = Managed('fault_web', [
            'ros2', 'launch', 'husky_sensor_sim', 'fault_web.launch.py',
        ], os.path.join(log_dir, 'fault_web.log'))

        ok, reason = wait_for_stack(LAUNCH_SETTLE_SEC, log=_log)
        if not ok:
            result['reason'] = f'readiness: {reason}'
            return result

        recorder = Managed('recorder', [
            'ros2', 'bag', 'record', '--use-sim-time',
            '-o', bagdir, *RECORD_TOPICS,
        ], os.path.join(log_dir, 'recorder.log'))

        ok, reason = wait_for_recorder(list(RECORD_TOPICS),
                                       RECORDER_WAIT_SEC, log=_log)
        if not ok:
            result['reason'] = f'recorder: {reason}'
            return result

        driver = subprocess.run([
            'ros2', 'run', 'aiasf_scenarios', 'scenario_driver',
            '--spec', spec_path,
            '--applied-out', applied_path,
            '--ros-args', '-p', 'use_sim_time:=true',
        ], timeout=spec.duration_sec * 4 + 120)
        if driver.returncode != 0:
            result['reason'] = f'scenario_driver exited {driver.returncode}'
            # Fall through: the bag is still finalized and kept for diagnosis.

    except subprocess.TimeoutExpired:
        result['reason'] = 'scenario_driver timed out'
    except KeyboardInterrupt:
        result['reason'] = 'interrupted'
        raise
    finally:
        # Recorder first: it needs a live /clock to flush and write
        # metadata.yaml, which the launches are about to take away.
        if recorder is not None:
            recorder.stop(RECORDER_FINALIZE_SEC)
        for managed in (fault_web, sim):
            if managed is not None:
                managed.stop(LAUNCH_SHUTDOWN_SEC)
        gz_ok, gz_reason = ensure_gazebo_gone(force=force_kill_gazebo)
        if not gz_ok:
            _log(f'  WARNING: {gz_reason}')

    applied = {}
    if os.path.exists(applied_path):
        with open(applied_path) as f:
            applied = json.load(f)

    bag_ok, bag_reason, counts = check_bag(bagdir)
    write_scenario_json(bagdir, spec, applied, counts, {
        'wall_sec': round(time.monotonic() - started, 1),
        'gazebo_teardown': gz_reason,
    })

    if result['reason']:
        return result
    if not bag_ok:
        result['reason'] = f'bag: {bag_reason}'
        return result

    rejected = [a for a in applied.get('applied_schedule', [])
                if a.get('ok') is False]
    if rejected:
        result['reason'] = f'{len(rejected)} fault stage(s) rejected'
        return result

    result['ok'] = True
    result['reason'] = bag_reason
    _log(f'[{spec.run_id}] recorded {sum(counts.values())} msgs in '
         f'{time.monotonic() - started:.0f}s wall')

    if do_export:
        result['exports'] = export_bag(bagdir, spec.run_id, dataset_root)
        if not all(e['ok'] for e in result['exports']):
            result['ok'] = False
            result['reason'] = 'one or more exports failed'
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', required=True, help='scenario spec (YAML or JSON)')
    p.add_argument('--bag-root', default=DEFAULT_BAG_ROOT)
    p.add_argument('--dataset-root', default=DEFAULT_DATASET_ROOT)
    p.add_argument('--export', action=argparse.BooleanOptionalAction,
                   default=True, help='export the bag to CSV after recording')
    p.add_argument('--skip-existing', action=argparse.BooleanOptionalAction,
                   default=True, help='skip a run whose bag is already finalized')
    p.add_argument('--force-kill-gazebo', action=argparse.BooleanOptionalAction,
                   default=True,
                   help='SIGKILL any gzserver/gzclient surviving teardown')
    args = p.parse_args(argv)

    spec = load_spec(args.spec)
    result = run_one(spec, bag_root=args.bag_root,
                     dataset_root=args.dataset_root,
                     do_export=args.export,
                     force_kill_gazebo=args.force_kill_gazebo,
                     skip_existing=args.skip_existing)
    print(json.dumps(result, indent=2))
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
