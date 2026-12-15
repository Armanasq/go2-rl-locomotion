"""Learning-dynamics figures from the evaluation battery (runs/<run>/battery) and the training logs.
Every number plotted is read from those files; nothing is smoothed except where a caption says so.
usage: .venv-eval/bin/python dynamics/figs.py [run=Cd] [which=all]"""
import json, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import style as S

RUN = sys.argv[1] if len(sys.argv) > 1 else 'Cd'


def M(x):
    return np.asarray(x) / 1e6


def fig_training(run=RUN):
    """Return, episode length and the policy's mean std over training, from the evaluation rows of progress.jsonl."""
    P = S.progress(run); st = M([r['step'] for r in P])
    T = S.training_rows(run)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.6))
    ax[0].plot(st, [r['eval/episode_reward'] for r in P], color=S.RUN_COLOR.get(run, S.SERIES[0]), marker='o', ms=3)
    ax[0].set_title('Evaluation return (128 episodes)'); ax[0].set_xlabel('environment steps (M)')
    ax[1].plot(st, [r['eval/avg_episode_length'] for r in P], color=S.RUN_COLOR.get(run, S.SERIES[0]), marker='o', ms=3)
    ax[1].set_title('Episode length (policy steps, max 1000)'); ax[1].set_xlabel('environment steps (M)')
    key = next((k for k in ('training/policy_dist_mean_std', 'training/entropy_loss') if T and k in T[-1]), None)
    if key:
        ax[2].plot(M([r['step'] for r in T]), [r[key] for r in T], color=S.INK2, lw=1.0)
        ax[2].set_title('Policy std during training (mean over batch)'); ax[2].set_xlabel('environment steps (M)')
    return S.save(fig, f'{run}_training')


def fig_reward_terms(run=RUN):
    """Every reward term's per-episode sum at each evaluation (small multiples, one axis each)."""
    P = S.progress(run); st = M([r['step'] for r in P])
    keys = sorted(k for k in P[0] if k.startswith('eval/episode_reward/') and not k.endswith('_std'))
    n = len(keys); c = 6; r_ = int(np.ceil(n / c))
    fig, axs = plt.subplots(r_, c, figsize=(12, 1.9 * r_), sharex=True)
    for a, k in zip(axs.flat, keys):
        y = np.array([r[k] for r in P]); a.plot(st, y, color=S.SERIES[0] if y[-1] >= 0 else S.SERIES[1], lw=1.4)
        a.set_title(k.split('/')[-1].replace('_', ' '), fontsize=8.5); a.tick_params(labelsize=7.5)
    for a in list(axs.flat)[n:]:
        a.axis('off')
    for a in axs[-1]:
        a.set_xlabel('steps (M)', fontsize=8)
    fig.suptitle('Reward terms, sum over an evaluation episode (blue: ends positive, orange: ends negative)',
                 x=0.01, ha='left', fontsize=9.5, fontweight='bold')
    fig.tight_layout()
    return S.save(fig, f'{run}_reward_terms')


def fig_capabilities(run=RUN):
    """Emergence timeline: course tracking per segment, robustness, gait, exploit indicators, against steps."""
    B = S.battery(run); st = M([b[0] for b in B])
    fig, ax = plt.subplots(4, 1, figsize=(9.5, 10.5), sharex=True)
    # (a) tracking error per moving segment, NaN after a fall
    for i, name, col in ((1, 'forward 0.5 m/s', S.SERIES[0]), (2, 'forward 1.0 m/s', S.SERIES[1]),
                         (3, 'turn 0.8 rad/s', S.SERIES[2]), (4, 'lateral 0.4 m/s', S.SERIES[3]),
                         (5, 'backward 0.5 m/s', S.SERIES[4])):
        y = []
        for _, s, _ in B:
            t = S.seg(s, i)['track']
            y.append(np.nan if t is None else (t['ewz'] / 0.8 if i == 3 else t['exy'] / abs(S.seg(s, i)['cmd'][0] or S.seg(s, i)['cmd'][1])))
        ax[0].plot(st, y, color=col, label=name, marker='o', ms=2.5)
    ax[0].set_yscale('log'); ax[0].set_ylim(0.005, 2); ax[0].legend(ncol=5, loc='upper right', fontsize=8)
    ax[0].set_title('Course tracking: mean |error| / |command| per segment (log; gaps = fell earlier in the course)')
    ax[0].axhline(0.2, color=S.INK2, lw=1.2, ls=(0, (6, 4))); ax[0].text(st[-1], 0.21, '20 % of command', ha='right', va='bottom', color=S.INK2, fontsize=8)
    # (b) robustness
    ax[1].plot(st, [S.push_threshold(s) for _, s, _ in B], color=S.SERIES[0], marker='o', ms=2.5, label='push survived, both sides (N s)')
    ax[1].set_title('Largest lateral push survived while walking at 0.5 m/s (N s; 10-50 tested)')
    ax[2].plot(st, [100 * S.terrain_survival(s, ('rough',)) for _, s, _ in B], color=S.SERIES[0], label='rough 1-4 cm', marker='o', ms=2.5)
    ax[2].plot(st, [100 * S.terrain_survival(s, ('slope',)) for _, s, _ in B], color=S.SERIES[1], label='slopes ±5-15°', marker='o', ms=2.5)
    ax[2].plot(st, [100 * S.terrain_survival(s, ('step',)) for _, s, _ in B], color=S.SERIES[2], label='steps 3-9 cm', marker='o', ms=2.5)
    ax[2].plot(st, [100 * np.mean([x['fell_t'] is None for x in s['B3']]) for _, s, _ in B], color=S.SERIES[3], label='command grid, flat', marker='o', ms=2.5)
    ax[2].set_ylim(-3, 103); ax[2].legend(ncol=4, loc='lower right', fontsize=8)
    ax[2].set_title('Rollouts without a fall (%), unseen terrain and the flat command grid')
    # (d) exploit indicators
    ax[3].plot(st, [s['B1']['standstill'] for _, s, _ in B], color=S.SERIES[0], label='standing still under a command', marker='o', ms=2.5)
    ax[3].plot(st, [s['B1']['other_frac'] for _, s, _ in B], color=S.SERIES[1], label='non-foot ground contact', marker='o', ms=2.5)
    ax[3].plot(st, [s['B1']['chatter'] for _, s, _ in B], color=S.SERIES[2], label='action power above 10 Hz', marker='o', ms=2.5)
    ax[3].plot(st, [s['B1']['sat'] for _, s, _ in B], color=S.SERIES[3], label='saturated actions', marker='o', ms=2.5)
    ax[3].set_ylim(-0.03, 1.03); ax[3].legend(ncol=2, loc='upper right', fontsize=8)
    ax[3].set_title('Exploit indicators on the course (fraction of policy steps; chatter: fraction of action power)')
    ax[3].set_xlabel('environment steps (M)')
    fig.tight_layout()
    return S.save(fig, f'{run}_capabilities')


def fig_gait(run=RUN):
    """Gait statistics on the forward 0.5 m/s segment for every checkpoint: stride frequency, duty factor, phase offsets."""
    B = S.battery(run); st = M([b[0] for b in B])
    fig, ax = plt.subplots(3, 1, figsize=(9.5, 7), sharex=True)
    G = [S.seg(s, 1)['gait'] for _, s, _ in B]
    ax[0].plot(st, [np.nan if g is None else g['stride_hz'] for g in G], color=S.SERIES[0], marker='o', ms=2.5)
    ax[0].set_title('Stride frequency at 0.5 m/s (Hz, front-left touchdowns)')
    for j, f in enumerate(('FL', 'FR', 'RL', 'RR')):
        ax[1].plot(st, [np.nan if g is None else g['duty'][j] for g in G], color=S.FOOT_COLOR[f], label=f, marker='o', ms=2.5)
    ax[1].set_title('Duty factor (fraction of the segment in stance)', pad=22)
    ax[1].legend(ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8, borderaxespad=0.2)
    for j, f in enumerate(('FR', 'RL', 'RR')):   # phase is circular: wrapped into [-0.25, 0.75) so a trot's 0 and 0.5 stay apart
        ax[2].scatter(st, [np.nan if g is None or g.get('phase') is None or g['phase'][j + 1] is None
                           else (g['phase'][j + 1] + 0.25) % 1.0 - 0.25 for g in G],
                      color=S.FOOT_COLOR[f], s=14, label=f, zorder=3)
    for y in (0.0, 0.5):
        ax[2].axhline(y, color=S.INK2, lw=1.0, ls=(0, (6, 4)))
    ax[2].set_ylim(-0.27, 0.77); ax[2].set_yticks([-0.25, 0, 0.25, 0.5, 0.75])
    ax[2].legend(ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8, borderaxespad=0.2)
    ax[2].set_title('Touchdown phase relative to front-left (cycles; a trot has FR and RL at 0.5, RR at 0)', pad=22)
    ax[2].set_xlabel('environment steps (M)')
    labels = [S.gait_label(g) for g in G]
    fig.tight_layout()
    S.save(fig, f'{run}_gait')
    return labels


def fig_footfall(run=RUN, ks=S.SELECTED, t0=4.0, t1=6.0):
    """Footfall diagrams (stance = bar) for the registered checkpoints over 2 s of the forward 0.5 m/s segment."""
    B = S.battery(run); ks = [k for k in ks if k < len(B)]
    fig, axs = plt.subplots(len(ks), 1, figsize=(8.5, 0.62 * len(ks) + 0.6), sharex=True)
    for a, k in zip(np.atleast_1d(axs), ks):
        step, s, d = B[k]; z = np.load(d / 'B1.npz'); t = z['h_t']; m = (t > t0) & (t <= t1)
        st = z['h_f'][m] > 1.0; tt = t[m]
        for j, f in enumerate(('FL', 'FR', 'RL', 'RR')):
            on = np.flatnonzero(np.diff(np.r_[0, st[:, j].astype(int), 0]))
            for a0, a1 in zip(on[::2], on[1::2]):
                a.add_patch(Rectangle((tt[a0] if a0 < len(tt) else t1, 3 - j - 0.38), (tt[min(a1, len(tt)) - 1] - tt[a0]) + 0.004, 0.76,
                                      color=S.FOOT_COLOR[f], lw=0))
        a.set_ylim(-0.6, 3.6); a.set_yticks(range(4)); a.set_yticklabels(['RR', 'RL', 'FR', 'FL'], fontsize=7)
        a.grid(False); a.set_xlim(t0, t1)
        fell = s['B1']['fell_t']
        lab = f'{step / 1e6:.1f} M' + ('' if fell is None or fell > t1 else f'  (fell at {fell:.1f} s)')
        g = S.seg(s, 1)['gait']; lab += '' if g is None else f'  {S.gait_label(g)}'
        a.text(1.005, 0.5, lab, transform=a.transAxes, va='center', fontsize=8)
    np.atleast_1d(axs)[-1].set_xlabel('time in the course (s), command vx 0.5 m/s')
    np.atleast_1d(axs)[0].set_title('Foot contacts (normal force > 1 N) at the registered checkpoints')
    fig.tight_layout()
    return S.save(fig, f'{run}_footfall')


def fig_grid_heatmap(run=RUN):
    """Command grid: |error| / |command| for each command (rows) and checkpoint (columns); falls in black."""
    B = S.battery(run); cmds = [x['cmd'] for x in B[0][1]['B3']]
    E = np.full((len(cmds), len(B)), np.nan); F = np.zeros_like(E, bool)
    for j, (_, s, _) in enumerate(B):
        for i, x in enumerate(s['B3']):
            if x['fell_t'] is not None:
                F[i, j] = True
            elif x['track'] is not None:
                c = np.array(x['cmd']); mag = np.hypot(c[0], c[1])
                E[i, j] = (x['track']['exy'] / mag if mag > 0 else
                           x['track']['ewz'] / abs(c[2]) if c[2] else x['track']['exy'] / 0.1)   # stand: error / 0.1 m/s
    from matplotlib.colors import ListedColormap, LogNorm
    cm = ListedColormap(S.SEQ).with_extremes(bad='#191919')
    fig, a = plt.subplots(figsize=(10, 5))
    im = a.imshow(np.where(F, np.nan, E), aspect='auto', cmap=cm, norm=LogNorm(0.01, 1.0), interpolation='nearest',
                  extent=(-0.5, len(B) - 0.5, len(cmds) - 0.5, -0.5))
    lab = [f'vx {c[0]:+.2f}' if c[0] else (f'vy {c[1]:+.1f}' if c[1] else (f'wz {c[2]:+.1f}' if c[2] else 'stand (/0.1)')) for c in cmds]
    a.set_yticks(range(len(cmds))); a.set_yticklabels(lab, fontsize=7.5); a.grid(False)
    tk = [k for k in S.SELECTED if k < len(B)]
    a.set_xticks(tk); a.set_xticklabels([f'{B[k][0] / 1e6:.0f}' for k in tk], fontsize=7.5)
    a.set_xlabel('checkpoint (environment steps, M)')
    cb = fig.colorbar(im, ax=a, fraction=0.025, pad=0.01); cb.set_label('|error| / |command| (black: fell)', fontsize=8)
    a.set_title('Command grid, 6 s per command from a standing start')
    return S.save(fig, f'{run}_grid_heatmap')


def fig_terrain_heatmap(run=RUN):
    B = S.battery(run); keys = []
    for x in B[0][1]['B4']:
        k = (x['kind'], x['level'])
        if k not in keys:
            keys.append(k)
    V = np.zeros((len(keys), len(B))); D = np.zeros_like(V)
    for j, (_, s, _) in enumerate(B):
        for i, k in enumerate(keys):
            r = [x for x in s['B4'] if (x['kind'], x['level']) == k]
            V[i, j] = np.mean([x['fell_t'] is None for x in r]); D[i, j] = np.mean([x['x'] for x in r])
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(wspace=0.35))
    lab = [f'rough {k[1] * 100:.0f} cm RMS' if k[0] == 'rough' else (f'slope {k[1]:+d}°' if k[0] == 'slope' else f'step {k[1] * 100:.0f} cm') for k in keys]
    for a, Z, cl, title, vr in ((ax[0], V, 'rollouts without a fall (of 5)', 'Survival', (0, 1)),
                                (ax[1], D, 'mean x after 10 s (m)', 'Distance made good, command 0.5 m/s for 9 s', (0, 4.5))):
        im = a.imshow(Z, aspect='auto', cmap=ListedColormap(S.SEQ), vmin=vr[0], vmax=vr[1], interpolation='nearest')
        a.set_yticks(range(len(keys))); a.set_yticklabels(lab, fontsize=7.5); a.grid(False)
        tk = [k for k in S.SELECTED if k < len(B)]
        a.set_xticks(tk); a.set_xticklabels([f'{B[k][0] / 1e6:.0f}' for k in tk], fontsize=7.5)
        a.set_xlabel('checkpoint (environment steps, M)'); a.set_title(title)
        cb = fig.colorbar(im, ax=a, fraction=0.04, pad=0.01); cb.set_label(cl, fontsize=8)
    return S.save(fig, f'{run}_terrain_heatmap')


def fig_joints(run=RUN, ks=(1, 3, 8, 20, 90), t0=4.0, t1=6.0):
    """Front-left thigh and calf angles (phase portrait) and calf torque over 2 s of the forward segment."""
    B = S.battery(run); ks = [k for k in ks if k < len(B)]
    fig, ax = plt.subplots(2, len(ks), figsize=(2.3 * len(ks), 4.6), squeeze=False)
    for c, k in enumerate(ks):
        step, s, d = B[k]; z = np.load(d / 'B1.npz'); t = z['t']; m = (t > t0) & (t <= t1)
        col = S.SEQ[3 + min(9, c * 2)]
        if m.sum() < 5:
            ax[0, c].text(0.5, 0.5, 'fell before 4 s', ha='center', transform=ax[0, c].transAxes); continue
        ax[0, c].plot(z['q'][m, 1], z['q'][m, 2], color=S.SERIES[0], lw=1.2)
        ax[0, c].plot(0.9, -1.8, 'o', color=S.INK2, ms=4)
        ax[0, c].set_title(f'{step / 1e6:.1f} M', fontsize=9); ax[0, c].set_xlabel('FL thigh (rad)', fontsize=8)
        ax[1, c].plot(t[m], z['tau'][m, 2], color=S.SERIES[1], lw=1.2); ax[1, c].set_xlabel('t (s)', fontsize=8)
        ax[0, c].set_xlim(0.2, 1.6); ax[0, c].set_ylim(-2.7, -1.0); ax[1, c].set_ylim(-25, 25)
    ax[0, 0].set_ylabel('FL calf (rad)'); ax[1, 0].set_ylabel('FL calf torque (N m)')
    fig.suptitle('Front-left leg at 0.5 m/s: joint-space cycle (grey dot: home pose) and calf torque', x=0.01, ha='left',
                 fontsize=9.5, fontweight='bold')
    fig.tight_layout()
    return S.save(fig, f'{run}_joints')


def fig_actions(run=RUN):
    """Distribution of the deterministic action (tanh mean, all 12 joints) on the course, per checkpoint, and the
    policy's own std."""
    B = S.battery(run); bins = np.linspace(-1, 1, 41); H = []; sd = []; st = []
    for step, s, d in B:
        z = np.load(d / 'B1.npz'); h, _ = np.histogram(z['act'].ravel(), bins, density=True); H.append(h)
        sd.append(z['std'].mean()); st.append(step / 1e6)
    from matplotlib.colors import ListedColormap, LogNorm
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 5.2), sharex=True, gridspec_kw=dict(height_ratios=(2.2, 1)))
    im = ax[0].pcolormesh(st, 0.5 * (bins[1:] + bins[:-1]), np.array(H).T + 1e-3, cmap=ListedColormap(S.SEQ),
                          norm=LogNorm(1e-2, 20), shading='nearest')
    ax[0].set_ylabel('action (tanh units)'); ax[0].grid(False)
    ax[0].set_title('Action distribution on the course, all joints (density, log colour)')
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).set_label('density', fontsize=8)
    ax[1].plot(st, sd, color=S.SERIES[0], marker='o', ms=2.5); ax[1].set_ylabel('mean std')
    ax[1].set_title('Exploration noise the policy outputs (softplus + 0.001), mean over joints and course')
    ax[1].set_xlabel('environment steps (M)')
    return S.save(fig, f'{run}_actions')


def fig_forces(run=RUN, ks=(1, 3, 8, 20, 90), t0=4.0, t1=5.0):
    B = S.battery(run); ks = [k for k in ks if k < len(B)]
    fig, ax = plt.subplots(len(ks), 1, figsize=(8.5, 1.25 * len(ks) + 0.5), sharex=True, squeeze=False)
    for r, k in enumerate(ks):
        step, s, d = B[k]; z = np.load(d / 'B1.npz'); t = z['h_t']; m = (t > t0) & (t <= t1)
        for j, f in enumerate(('FL', 'FR', 'RL', 'RR')):
            ax[r, 0].plot(t[m], z['h_f'][m, j], color=S.FOOT_COLOR[f], lw=1.1, label=f)
        ax[r, 0].text(1.005, 0.5, f'{step / 1e6:.1f} M', transform=ax[r, 0].transAxes, fontsize=8, va='center')
        ax[r, 0].set_ylim(0, 160)
    ax[0, 0].legend(ncol=4, loc='upper right'); ax[0, 0].set_title('Normal contact force per foot (N), forward 0.5 m/s; total weight 149 N')
    ax[-1, 0].set_xlabel('time in the course (s)')
    fig.tight_layout()
    return S.save(fig, f'{run}_forces')


def fig_tracking(run=RUN, ks=(1, 3, 8, 90)):
    """Commanded vs measured vx, vy and yaw rate over the whole course for a few checkpoints."""
    B = S.battery(run); ks = [k for k in ks if k < len(B)]
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True)
    for c, k in enumerate(ks):
        step, s, d = B[k]; z = np.load(d / 'B1.npz'); col = S.SERIES[c]
        for i, (y, lab) in enumerate(((z['v'][:, 0], 'vx (m/s)'), (z['v'][:, 1], 'vy (m/s)'), (z['wz'], 'yaw rate (rad/s)'))):
            ax[i].plot(z['t'], y, color=col, lw=1.0, label=f'{step / 1e6:.1f} M' if i == 0 else None); ax[i].set_ylabel(lab)
    z = np.load(B[ks[-1]][2] / 'B1.npz')
    for i in range(3):
        ax[i].plot(z['t'], z['cmd'][:, i], color=S.INK, lw=1.2, ls=(0, (6, 4)), label='command' if i == 0 else None)
    ax[0].legend(ncol=len(ks) + 1, loc='upper right'); ax[0].set_title('The 26 s course: command and measured body velocity')
    ax[-1].set_xlabel('time (s)')
    fig.tight_layout()
    return S.save(fig, f'{run}_tracking')


def fig_methods(runs=('A', 'A2', 'A3', 'B', 'C', 'D')):
    """How the design decisions change emergence: per run, checkpoints' forward tracking, push threshold, terrain survival."""
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2))
    for run in runs:
        B = S.battery(run)
        if not B:
            continue
        st = M([b[0] for b in B]); col = S.RUN_COLOR[run]
        P = S.progress(run)
        ax[0].plot(M([r['step'] for r in P]), [r['eval/episode_vel_err_xy'] / max(r['eval/avg_episode_length'], 1) for r in P], color=col, label=run, marker='o', ms=2.5)
        e = [np.nan if S.seg(s, 1)['track'] is None else S.seg(s, 1)['track']['exy'] for _, s, _ in B]
        ax[1].plot(st, e, color=col, label=run, marker='o', ms=2.5)
        ax[2].plot(st, [S.push_threshold(s) for _, s, _ in B], color=col, marker='o', ms=2.5)
        ax[3].plot(st, [np.mean([x['x'] for x in s['B4']]) for _, s, _ in B], color=col, marker='o', ms=2.5)
    ax[0].set_title('Training eval: speed error per step (m/s)'); ax[0].legend(ncol=2)
    ax[1].set_title('Course, forward 0.5 m/s: error (m/s, log)'); ax[1].set_yscale('log')
    ax[2].set_title('Push survived (N s)'); ax[3].set_title('Unseen terrain: distance in 10 s (m)')
    for a in ax:
        a.set_xlabel('environment steps (M)')
    fig.tight_layout()
    return S.save(fig, 'methods_comparison')


ALL = dict(training=fig_training, reward_terms=fig_reward_terms, capabilities=fig_capabilities, gait=fig_gait,
           footfall=fig_footfall, grid=fig_grid_heatmap, terrain=fig_terrain_heatmap, joints=fig_joints,
           actions=fig_actions, forces=fig_forces, tracking=fig_tracking)

if __name__ == '__main__':
    which = sys.argv[2].split(',') if len(sys.argv) > 2 else list(ALL)
    for w in which:
        print(w, ALL[w]() if w != 'methods' else fig_methods())
