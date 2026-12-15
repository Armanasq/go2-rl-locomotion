"""Step 4 training curves from runs/<name>/progress.jsonl, for one or more runs overlaid.
Panels: eval return, eval episode length, training episode length (stochastic policy), eval reward per term, eval
velocity-tracking errors, policy std, entropy loss, value loss, learning rate, measured throughput (Δsteps / Δwall between
records; brax's own training/sps overstates by num_resets_per_eval, see REPORT).
usage: python smoke/fig_step4.py <out_stem> run1 [run2 ...]"""
import json, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from paths import MODULES; sys.path.insert(0, str(MODULES)); import figstyle as fs  # noqa: E402

TERMS = ['tracking_lin_vel', 'tracking_ang_vel', 'pose', 'feet_air_time', 'lin_vel_z', 'ang_vel_xy', 'orientation',
         'torques', 'energy', 'action_rate', 'stand_still', 'dof_pos_limits', 'feet_slip', 'feet_clearance', 'feet_height',
         'termination']


def load(name):
    R = [json.loads(l) for l in (HERE.parent / 'runs' / name / 'progress.jsonl').read_text().splitlines()]
    ev = [r for r in R if 'eval/episode_reward' in r]; tr = [r for r in R if 'eval/episode_reward' not in r and 'episode/length' in r]
    return ev, tr


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    data = {n: load(n) for n in runs}
    cols = [fs.C['est'], fs.C['plan'], fs.C['est2'], fs.C['good'], fs.C['bad'], fs.C['gt']]
    fig, axs = plt.subplots(3, 4, figsize=(15, 9.5)); ax = axs.ravel()
    for k, (n, (ev, tr)) in enumerate(data.items()):
        c = cols[k % len(cols)]
        se = np.array([r['step'] for r in ev]) / 1e6; st = np.array([r['step'] for r in tr]) / 1e6
        g = lambda rows, key: np.array([r.get(key, np.nan) for r in rows], float)
        ax[0].errorbar(se, g(ev, 'eval/episode_reward'), g(ev, 'eval/episode_reward_std'), color=c, marker='o', ms=3, capsize=2, label=n)
        ax[1].plot(se, g(ev, 'eval/avg_episode_length'), color=c, marker='o', ms=3, label=n)
        ax[2].plot(st, g(tr, 'episode/length'), color=c, lw=0.8, label=n)
        L = g(ev, 'eval/avg_episode_length')       # brax eval metrics are sums over the episode: divide for per-step means
        if k == 0:
            for j, t in enumerate(TERMS):
                ax[3].plot(se, g(ev, f'eval/episode_reward/{t}') / L, lw=1, label=t, color=plt.cm.tab20(j / len(TERMS)))
        ax[4].plot(se, g(ev, 'eval/episode_vel_err_xy') / L, color=c, marker='o', ms=3, label=f'{n} xy speed')
        ax[4].plot(se, g(ev, 'eval/episode_yaw_err') / L, color=c, marker='s', ms=3, ls='--', label=f'{n} yaw rate')
        ax[5].plot(st, g(tr, 'episode/policy_dist_mean_std'), color=c, lw=1, label=f'{n} mean')
        ax[5].fill_between(st, g(tr, 'episode/policy_dist_min_std'), g(tr, 'episode/policy_dist_max_std'), color=c, alpha=0.15)
        ax[6].plot(st, g(tr, 'episode/entropy_loss'), color=c, lw=0.8, label=n)
        ax[7].plot(st, g(tr, 'episode/v_loss'), color=c, lw=0.8, label=n); ax[7].set_yscale('log')
        ax[8].plot(st, g(tr, 'episode/learning_rate'), color=c, lw=1, label=n)
        ax[9].plot(st, g(tr, 'episode/policy_loss'), color=c, lw=0.8, label=n)
        ax[10].plot(st, g(tr, 'episode/kl_mean'), color=c, lw=0.8, label=n)
        steps, wall = g(tr, 'step'), g(tr, 'wall_s')
        fps = np.diff(steps) / np.maximum(np.diff(wall), 1e-9)
        ax[11].plot(st[1:], fps / 1e3, color=c, lw=0.8, label=n)
    titles = ['eval return (128 envs, deterministic, ±1 sd)', 'eval episode length (steps of 20 ms)',
              'training: mean length of the last 100 episodes that ended\n(stochastic policy; falls overrepresented)',
              f'eval reward per term, per-step mean, scale applied, before x dt ({runs[0]})',
              'eval tracking error, per-step mean (m/s, rad/s)', 'policy std (min to max band)', 'entropy loss', 'value loss',
              'learning rate', 'policy loss', 'KL (mean)', 'throughput, k env steps / s (Δstep/Δwall)']
    for a, t in zip(ax, titles):
        a.set_title(t, fontsize=9); a.set_xlabel('env steps (M)', fontsize=8)
    ax[3].legend(fontsize=5.5, ncol=2); ax[0].legend(fontsize=7); ax[4].legend(fontsize=6); ax[11].legend(fontsize=7)
    fs.save(fig, HERE.parent / 'figures' / out)
    print('ok', {n: (len(e), len(t)) for n, (e, t) in data.items()})


if __name__ == '__main__':
    main()
