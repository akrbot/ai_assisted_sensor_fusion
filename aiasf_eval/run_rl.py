"""Replay one bag through the built-in robot_localization EKF (local + global).

    source install/setup.bash
    python3 aiasf_eval/run_rl.py --bag ~/bags_eval/<run> --heading rate \
        --out ~/eval_loc/traj_rate/<run>__rl.csv --domain 51

Uses husky_bringup's own noisy-input configs (ekf_noisy.yaml,
ekf_global_noisy.yaml) unchanged, except --heading rate turns off imu0 yaw
(same switch as replay_custom.py). The bag is played with --clock so the
nodes run on the recorded sim time. Each job takes its own ROS_DOMAIN_ID so
several can run in parallel without seeing each other (or a live sim).

Output: t, rl_local_{x,y,yaw}, rl_global_{x,y,yaw} as raw message streams
(header stamps), merged by the analysis step onto the GT grid.
"""

import argparse
import math
import os
import signal
import subprocess
import sys
import tempfile
import time

import yaml
from ament_index_python.packages import get_package_share_directory

SENSOR_TOPICS = ['/wheel/odom_noisy', '/imu/data_noisy', '/odometry/gps_noisy']


def make_params(src, node_name, heading):
    doc = yaml.safe_load(open(src))
    params = doc[next(iter(doc))]['ros__parameters']
    params['use_sim_time'] = True
    params['publish_tf'] = False
    if heading == 'rate':
        cfg = list(params['imu0_config'])
        cfg[5] = False
        params['imu0_config'] = cfg
    f = tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False)
    yaml.safe_dump({node_name: {'ros__parameters': params}}, f)
    f.close()
    return f.name


def recorder_main(out_path, done_flag):
    """Child process: subscribe to both outputs until done_flag exists."""
    import rclpy
    from nav_msgs.msg import Odometry
    rclpy.init()
    node = rclpy.create_node('rl_recorder')
    rows = {'local': [], 'global': []}

    def cb(key):
        def f(m):
            q = m.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            rows[key].append((t, m.pose.pose.position.x, m.pose.pose.position.y, yaw))
        return f
    node.create_subscription(Odometry, '/rl/local', cb('local'), 1000)
    node.create_subscription(Odometry, '/rl/global', cb('global'), 1000)
    while not os.path.exists(done_flag):
        rclpy.spin_once(node, timeout_sec=0.1)
    for _ in range(20):
        rclpy.spin_once(node, timeout_sec=0.05)
    with open(out_path, 'w') as f:
        f.write('which,t,x,y,yaw\n')
        for k, rs in rows.items():
            for r in rs:
                f.write(f'{k},{r[0]:.6f},{r[1]:.6f},{r[2]:.6f},{r[3]:.6f}\n')
    print(f'recorded local {len(rows["local"])} global {len(rows["global"])}')
    node.destroy_node()
    rclpy.shutdown()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bag', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--heading', choices=('abs', 'rate'), default='abs')
    p.add_argument('--domain', type=int, default=51)
    p.add_argument('--rate', type=float, default=2.0)
    p.add_argument('--_record', default=None, help=argparse.SUPPRESS)
    p.add_argument('--_flag', default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a._record:
        recorder_main(a._record, a._flag)
        return

    env = dict(os.environ, ROS_DOMAIN_ID=str(a.domain), ROS_LOCALHOST_ONLY='1')
    share = get_package_share_directory('husky_bringup')
    p_local = make_params(os.path.join(share, 'config', 'ekf_noisy.yaml'), 'rl_local', a.heading)
    p_global = make_params(os.path.join(share, 'config', 'ekf_global_noisy.yaml'), 'rl_global', a.heading)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    flag = a.out + '.done'
    if os.path.exists(flag):
        os.remove(flag)

    procs = []
    devnull = subprocess.DEVNULL
    for name, pf, topic in (('rl_local', p_local, '/rl/local'),
                            ('rl_global', p_global, '/rl/global')):
        procs.append(subprocess.Popen(
            ['ros2', 'run', 'robot_localization', 'ekf_node', '--ros-args',
             '-r', f'__node:={name}', '--params-file', pf,
             '-r', f'/odometry/filtered:={topic}'],
            env=env, stdout=devnull, stderr=devnull, start_new_session=True))
    rec = subprocess.Popen([sys.executable, __file__, '--bag', a.bag, '--out', a.out,
                            '--_record', a.out, '--_flag', flag],
                           env=env, start_new_session=True)
    time.sleep(4.0)
    subprocess.run(['ros2', 'bag', 'play', a.bag, '--clock', '200', '--rate', str(a.rate),
                    '--topics'] + SENSOR_TOPICS,
                   env=env, stdout=devnull, stderr=devnull, check=False)
    time.sleep(1.0)
    open(flag, 'w').close()
    rec.wait(timeout=60)
    for pr in procs:
        os.killpg(pr.pid, signal.SIGINT)
    for pr in procs:
        try:
            pr.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(pr.pid, signal.SIGKILL)
    os.remove(flag)
    for f in (p_local, p_global):
        os.remove(f)


if __name__ == '__main__':
    main()
