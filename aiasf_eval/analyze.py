"""Metrics + figures for the robot_localization vs AI-assisted EKF comparison.

    python3 aiasf_eval/analyze.py --root ~/eval_loc --figdir <dir>

Reads ~/eval_loc/traj_{abs,rate}/<run>__{custom,rl}.csv, merges the
robot_localization streams onto the custom replay's ground-truth grid (latest
estimate at or before each GT stamp), and writes:
  <root>/results/metrics_<mode>.csv      one row per (run, filter)
  <root>/results/summary_<mode>.csv      per (family, motion) table, main filters
  <figdir>/loc_dots_<mode>.png           position RMSE per run, all filters
  <figdir>/loc_case_<run>__<mode>.png    path + error-vs-time + weights
Position error is planar Euclidean vs /gazebo/model_states; heading error is
the wrapped yaw difference. Both are over the whole run once a filter has
produced output (the robot stands still for the first 5 s).
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = '#1B2430', '#6B7684', '#D7DCE3'
C_RL, C_FIX, C_AI = '#2a78d6', '#eb6834', '#1baf7a'   # validated categorical set

# filter key -> (label, colour)  main comparison
MAIN = {
    'local': [('rl_local', 'Standard EKF (robot_localization)', C_RL),
              ('cl_aigate', 'AI-assisted EKF (proposed)', C_AI)],
    'global': [('rl_global', 'Standard EKF (robot_localization)', C_RL),
               ('cg_aigate', 'AI-assisted EKF (proposed)', C_AI)],
}
# reported in the metrics CSV only (ablation): our EKF with no AI
EXTRA = {'local': 'cl_fixed', 'global': 'cg_fixed'}
ABLATION = {'cl_ailin': 'AI, linear R/w (local)', 'cl_rbaseai': 'AI, R_base/w (local)',
            'cg_ailin': 'AI, linear R/w (global)', 'cg_rbaseai': 'AI, R_base/w (global)'}

FAMILY_LABEL = {
    'clean': 'Clean (no fault)', 'wheel_bias': 'Wheel bias', 'imu_gyro_bias': 'Gyro bias',
    'wheel_scale': 'Wheel scale*', 'wheel_noise': 'Wheel noise*',
    'wheel_failure': 'Wheel stuck*', 'imu_gyro_drift': 'Gyro drift*',
    'imu_gyro_noise': 'Gyro noise*',
}

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.edgecolor': GRID, 'axes.spines.top': False,
                     'axes.spines.right': False})


def parse_run(run):
    fam, lvl, motion, seed = run.split('__')
    return fam, lvl, motion


def load_run(root, mode, run):
    d = pd.read_csv(f'{root}/traj_{mode}/{run}__custom.csv')
    rl_path = f'{root}/traj_{mode}/{run}__rl.csv'
    if os.path.exists(rl_path):
        rl = pd.read_csv(rl_path)
        for k in ('local', 'global'):
            s = rl[rl.which == k].sort_values('t')
            i = np.searchsorted(s.t.values, d.t.values, side='right') - 1
            ok = i >= 0
            for c in ('x', 'y', 'yaw'):
                v = np.full(len(d), np.nan)
                v[ok] = s[c].values[i[ok]]
                d[f'rl_{k}_{c}'] = v
    return d


def errors(d, f):
    e = np.asarray(np.hypot(d[f + '_x'] - d.gt_x, d[f + '_y'] - d.gt_y), float)
    h = np.degrees(np.abs(np.angle(np.exp(1j * np.asarray(d[f + '_yaw'] - d.gt_yaw, float)))))
    return e, h


def metrics(root, mode):
    rows = []
    runs = sorted({os.path.basename(p).split('__custom')[0]
                   for p in glob.glob(f'{root}/traj_{mode}/*__custom.csv')})
    for run in runs:
        d = load_run(root, mode, run)
        fam, lvl, motion = parse_run(run)
        filters = [c[:-2] for c in d.columns if c.endswith('_x') and not c.startswith('gt')]
        for f in filters:
            e, h = errors(d, f)
            ok = np.isfinite(e)
            if not ok.any():
                continue
            rows.append(dict(run=run, family=fam, level=lvl, motion=motion,
                             filter=f, pos_rmse=np.sqrt(np.mean(e[ok] ** 2)),
                             pos_max=np.max(e[ok]), pos_final=e[ok][-1],
                             yaw_rmse=np.sqrt(np.nanmean(h[ok] ** 2)),
                             yaw_max=np.nanmax(h[ok])))
    return pd.DataFrame(rows)


def dot_plot(m, mode, figdir):
    runs = sorted(m.run.unique(), key=lambda r: (parse_run(r)[2], list(FAMILY_LABEL).index(parse_run(r)[0]) if parse_run(r)[0] in FAMILY_LABEL else 99, r))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.32 * len(runs) + 1.6), sharey=True)
    for ax, scope in zip(axes, ('local', 'global')):
        for j, (key, label, col) in enumerate(MAIN[scope]):
            sub = m[m['filter'] == key].set_index('run')
            ys = [i + (j - 0.5) * 0.3 for i in range(len(runs))]
            xs = [sub.pos_rmse.get(r, np.nan) for r in runs]
            ax.scatter(xs, ys, s=34, color=col, label=label, zorder=3,
                       edgecolor='white', linewidth=1.0)
        ax.set_xscale('log')
        ax.set_title(f'{scope.capitalize()} filter ({"wheel + IMU" if scope == "local" else "wheel + IMU + GPS"})',
                     fontsize=11, loc='left', color=INK)
        ax.set_xlabel('Position RMSE vs ground truth [m] (log scale)')
        ax.grid(axis='x', color=GRID, linewidth=0.8)
        for i in range(len(runs)):
            ax.axhline(i, color=GRID, linewidth=0.5, zorder=0)
    labels = []
    for r in runs:
        fam, lvl, motion = parse_run(r)
        tag = '' if r.split('__')[-1] not in PILOT_SEEDS else ' (L3, pilot test)'
        labels.append(f'{FAMILY_LABEL.get(fam, fam)} · {motion}{tag}')
    axes[0].set_yticks(range(len(runs)))
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=2, frameon=False,
               bbox_to_anchor=(0.6, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = f'{figdir}/loc_dots_{mode}.png'
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def case_plot(root, mode, run, figdir, scope='local'):
    d = load_run(root, mode, run)
    fam, lvl, motion = parse_run(run)
    onset = 40.0 + d.t.iloc[0]
    fig = plt.figure(figsize=(12, 6.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.35], height_ratios=[1, 1, 0.7],
                          hspace=0.35, wspace=0.22)
    ax_p = fig.add_subplot(gs[:, 0])
    ax_e = fig.add_subplot(gs[0, 1])
    ax_h = fig.add_subplot(gs[1, 1], sharex=ax_e)
    ax_w = fig.add_subplot(gs[2, 1], sharex=ax_e)
    ax_p.plot(d.gt_x, d.gt_y, color=INK, linewidth=2.2, linestyle=(0, (4, 3)),
              label='Ground truth', zorder=4)
    t = d.t - d.t.iloc[0]
    for key, label, col in MAIN[scope]:
        if f'{key}_x' not in d:
            continue
        e, h = errors(d, key)
        ax_p.plot(d[key + '_x'], d[key + '_y'], color=col, linewidth=2.0, label=label)
        ax_e.plot(t, e, color=col, linewidth=2.0, label=label)
        ax_h.plot(t, h, color=col, linewidth=2.0)
    ax_p.set_aspect('equal', adjustable='datalim')
    ax_p.set_xlabel('x [m]')
    ax_p.set_ylabel('y [m]')
    ax_p.set_title('Path (top view)', loc='left', fontsize=11)
    ax_p.grid(color=GRID, linewidth=0.6)
    ax_e.set_ylabel('Position\nerror [m]')
    ax_h.set_ylabel('Heading\nerror [deg]')
    ax_w.plot(t, d.w_wheel, color=MUTED, linewidth=2.0, label='w wheel')
    ax_w.plot(t, d.w_imu, color=INK, linewidth=2.0, linestyle=(0, (3, 2)), label='w IMU')
    ax_w.axhline(0.2, color=GRID, linewidth=1.0)
    ax_w.text(t.iloc[-1], 0.22, 'gate τ = 0.2', ha='right', va='bottom', fontsize=8, color=MUTED)
    ax_w.set_ylim(0, 1.08)
    ax_w.set_ylabel('Model\nweight w')
    ax_w.set_xlabel('Time since start [s]')
    ax_w.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
    for ax in (ax_e, ax_h, ax_w):
        ax.grid(color=GRID, linewidth=0.6)
        if fam != 'clean':
            ax.axvline(onset - d.t.iloc[0], color='#e34948', linewidth=1.2)
    if fam != 'clean':
        ax_e.text(onset - d.t.iloc[0] + 1, ax_e.get_ylim()[1] * 0.92, 'fault onset',
                  fontsize=8, color='#e34948', va='top')
    plt.setp(ax_e.get_xticklabels(), visible=False)
    plt.setp(ax_h.get_xticklabels(), visible=False)
    h, lab = ax_p.get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f'{FAMILY_LABEL.get(fam, fam).rstrip("*")} · {motion} · {scope} filter',
                 y=0.995, x=0.01, ha='left', fontsize=12, color=INK)
    fig.subplots_adjust(top=0.86, left=0.07, right=0.92, bottom=0.08)
    out = f'{figdir}/loc_case_{run}__{mode}__{scope}.png'
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


PILOT_SEEDS = {'s23497', 's95380', 's7929', 's18747'}


def summary(m):
    keep = [k for s in MAIN.values() for k, _, _ in s]
    sub = m[m['filter'].isin(keep)].copy()
    tab = sub.pivot_table(index=['family', 'motion'], columns='filter',
                          values='pos_rmse', aggfunc='mean')
    return tab[keep]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=os.path.expanduser('~/eval_loc'))
    p.add_argument('--figdir', required=True)
    p.add_argument('--case', action='append', default=[],
                   help='run[:scope] to draw a detailed case figure for')
    a = p.parse_args()
    os.makedirs(f'{a.root}/results', exist_ok=True)
    os.makedirs(a.figdir, exist_ok=True)
    for mode in ('rate', 'abs'):
        m = metrics(a.root, mode)
        if m.empty:
            continue
        m.to_csv(f'{a.root}/results/metrics_{mode}.csv', index=False)
        summary(m).round(3).to_csv(f'{a.root}/results/summary_{mode}.csv')
        print(f'== {mode}: {m.run.nunique()} runs')
        print(summary(m).round(3).to_string())
        print(dot_plot(m, mode, a.figdir))
        for c in a.case:
            run, _, scope = c.partition(':')
            if os.path.exists(f'{a.root}/traj_{mode}/{run}__custom.csv'):
                print(case_plot(a.root, mode, run, a.figdir, scope or 'local'))


if __name__ == '__main__':
    main()
