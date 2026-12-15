"""Figures and tables for the learning-dynamics page (site/pages/dynamics.html), from run Cd's battery
(runs/Cd/battery/ckpt_*/summary.json and B1.npz), its training log (runs/Cd/progress.jsonl), run C's battery at C's ten
checkpoints, runs/Cd/compare_C.json, runs/Cd/failures.json and the rendered media. dynamics/figs.py draws the whole run
at the PREREG checkpoints (0, 1, 2, 3, 5, 8, 13, 20, 45, 90), which skip 9, 10 and 11, where forward walking appears; the
figures here centre on that transition.

  figures/site/dynamics_emergence.svg   k 0-20: course tracking per segment, stride frequency, duty factor, push threshold
  figures/site/dynamics_footfall.svg    foot contacts at k 3, 8, 9, 10, 11, 90 on the forward 0.5 m/s and turn segments
  figures/site/dynamics_legs.svg        k 8, 9, 10, 11, 90: front-left joint cycle, foot normal forces, calf torque
  figures/site/dynamics_curve.svg       training evaluation (MJX) with the battery's milestones marked
  figures/site/dynamics_grid.svg        B3 command grid, |error| / |command| for every checkpoint
  figures/site/dynamics_terrain.svg     B4 survival and distance for every checkpoint
  figures/site/dynamics_c_cd.svg        C and Cd at C's ten checkpoint steps
  figures/site/dynamics_checks.json     smoke results and the numbers the page's tables are written from

Smoke checks (--smoke runs them alone; the figures are drawn only if all pass). Criteria written before the first run:
  K1 checkpoint k's step equals k x 2 293 760 for all 91 checkpoints (hand: 14 training steps x 163 840 per epoch,
     PREREG addendum 5), and there are 91 of them
  K2 standing load at k 0: over 1-2 s of the course (stand command), mean sum of the four foot normal forces / g equals
     the total mass read independently from the MJCF with ElementTree (sum of <inertial mass>) within 2 %. This checks
     the force traces that dynamics_legs plots
  K3 stride frequency at k 90, forward 0.5 m/s segment: an independent method, the first peak of the autocorrelation of
     the front-left stance flag (250 Hz, force > battery.F_CONTACT) over 3-6 s, gives a frequency within 3 % of the
     battery's stride_hz (mean interval between front-left touchdowns), which is the number plotted
  K4 the transition as stated in the brief: gait label on the forward 0.5 segment "no stepping" for k 0-8, "irregular"
     at 9, "trot" at 10, and speed error 0.501, 0.237, 0.093 m/s at k 8, 9, 10 (3 dp); the speed error is recomputed
     here from the raw 50 Hz trace (mean |v_xy - cmd_xy| over (3, 6] s) and must equal the summary to 1e-9
  K5 media accounting, frames = duration x fps counted with ffmpeg (a second tool, not the writer): time-lapse
     30 x (31 x 1.2 + 60 x 0.4) = 1836 frames; grid 26 s x 30 = 780 frames; every clip 2 s x 30 = 60 frames (k 0, 9,
     10, 90 counted); 91 clip files exist
  K6 C against Cd: compare_C.json's relative parameter distance recomputed here from the npz files with flattened
     arrays (0 at step 0, 0.40 at 22.9 M, 0.97 at the end, 2 dp), and both runs' checkpoint steps equal
  K7 no NaN in any B1 array used, and no warnings (run with python -W error)
usage: .venv-eval/bin/python -W error site/figscripts/dynamics.py [--smoke]"""
import json, pathlib, subprocess, sys, xml.etree.ElementTree as ET
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dynamics')); sys.path.insert(0, str(ROOT))
import style as S, battery as B  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.colors import ListedColormap, LogNorm  # noqa: E402

OUT = ROOT / 'figures' / 'site'
EPOCH = 14 * 163840
FFMPEG = ROOT / '.venv-rl/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2'
MARKS = ((3, 'k 3: steps when turning'), (9, 'k 9: first forward steps'), (10, 'k 10: trot'))
SEGS = ((1, 'forward 0.5 m/s'), (2, 'forward 1.0 m/s'), (3, 'turn 0.8 rad/s'), (4, 'lateral 0.4 m/s'),
        (5, 'backward 0.5 m/s'), (6, 'walk 0.5 + turn 0.5'))
FEET = ('FL', 'FR', 'RL', 'RR')


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'dynamics_{name}.svg'); fig.savefig(OUT / f'dynamics_{name}.png'); plt.close(fig)


def rel_err(s, i):
    """|error| / |command| on course segment i (yaw error / 0.8 for the turn); None after a fall."""
    t = S.seg(s, i)['track']
    if t is None:
        return np.nan
    c = S.seg(s, i)['cmd']
    return t['ewz'] / abs(c[2]) if i == 3 else t['exy'] / np.hypot(c[0], c[1])


def frames(p):
    out = subprocess.run([str(FFMPEG), '-i', str(p), '-map', '0:v:0', '-c', 'copy', '-f', 'null', '-'],
                         capture_output=True, text=True).stderr
    import re
    return int(re.findall(r'frame=\s*(\d+)', out)[-1])


def smoke(bat):
    res = {}
    steps = [b[0] for b in bat]
    res['K1'] = dict(n=len(bat), last=steps[-1], pass_=len(bat) == 91 and all(st == k * EPOCH for k, st in enumerate(steps))
                     and steps[-1] == 206438400)
    from paths import MODULES
    mass_xml = sum(float(e.get('mass')) for e in ET.parse(MODULES / 'assets/unitree_go2/go2.xml').iter('inertial'))
    z = np.load(bat[0][2] / 'B1.npz'); m = (z['h_t'] > 1.0) & (z['h_t'] <= 2.0)
    load = float(z['h_f'][m].sum(1).mean() / 9.81)
    res['K2'] = dict(mass_xml=mass_xml, load_kg=load, rel=abs(load / mass_xml - 1), pass_=abs(load / mass_xml - 1) < 0.02)
    z = np.load(bat[90][2] / 'B1.npz'); m = (z['h_t'] > 3.0) & (z['h_t'] <= 6.0)
    x = (z['h_f'][m, 0] > B.F_CONTACT).astype(float); x -= x.mean()
    ac = np.correlate(x, x, 'full')[len(x) - 1:]; ac /= ac[0]
    z0 = int(np.argmax(ac < 0)); lag = z0 + int(np.argmax(ac[z0:z0 + 250]))
    dt = float(np.median(np.diff(z['h_t'][m]))); hz_ac = 1.0 / (lag * dt)
    hz_b = S.seg(bat[90][1], 1)['gait']['stride_hz']
    res['K3'] = dict(autocorr_hz=hz_ac, battery_hz=hz_b, rel=abs(hz_ac / hz_b - 1), dt=dt, pass_=abs(hz_ac / hz_b - 1) < 0.03)
    labs = [S.gait_label(S.seg(s, 1)['gait']) for _, s, _ in bat[:11]]
    errs = {}
    for k in (8, 9, 10):
        z = np.load(bat[k][2] / 'B1.npz'); m = (z['t'] > 3.0) & (z['t'] <= 6.0)
        e = float(np.linalg.norm(z['v'][m] - z['cmd'][m, :2], axis=1).mean())
        errs[k] = dict(raw=e, summary=S.seg(bat[k][1], 1)['track']['exy'])
    res['K4'] = dict(labels=labs, errs=errs, pass_=labs == ['no stepping'] * 9 + ['irregular', 'trot']
                     and [round(errs[k]['raw'], 3) for k in (8, 9, 10)] == [0.501, 0.237, 0.093]
                     and all(abs(v['raw'] - v['summary']) < 1e-9 for v in errs.values()))
    med = ROOT / 'media' / 'dynamics'
    clips = sorted((med / 'Cd_clips').glob('k*.mp4'))
    fr = dict(timelapse=frames(med / 'Cd_timelapse.mp4'), grid=frames(med / 'Cd_grid.mp4'),
              clips={k: frames(med / 'Cd_clips' / f'k{k:02d}.mp4') for k in (0, 9, 10, 90)})
    want_tl = int(round(30 * (31 * 1.2 + 60 * 0.4)))
    res['K5'] = dict(frames=fr, want=dict(timelapse=want_tl, grid=780, clip=60), n_clips=len(clips),
                     pass_=fr['timelapse'] == want_tl and fr['grid'] == 780 and all(v == 60 for v in fr['clips'].values())
                     and len(clips) == 91)
    cmp_ = json.loads((ROOT / 'runs/Cd/compare_C.json').read_text()); rel = {}
    for tag, st in (('step0', 0), ('22.9M', 22937600), ('final', 206438400)):
        a = np.load(ROOT / f'runs/C/np/ckpt_{st:011d}.npz'); b = np.load(ROOT / f'runs/Cd/np/ckpt_{st:011d}.npz')
        keys = [k for k in a.files if k in ('mean', 'std') or k[0] in 'Wb' and k[1:].isdigit()]
        va = np.concatenate([a[k].astype(np.float64).ravel() for k in keys])
        vb = np.concatenate([b[k].astype(np.float64).ravel() for k in keys])
        rel[tag] = dict(mine=float(np.linalg.norm(va - vb) / np.linalg.norm(va)), file=cmp_[tag]['rel_norm'],
                        steps=(int(a['step']), int(b['step'])))
    res['K6'] = dict(rel=rel, pass_=rel['step0']['mine'] == 0.0 and round(rel['22.9M']['mine'], 2) == 0.40
                     and round(rel['final']['mine'], 2) == 0.97 and all(v['steps'][0] == v['steps'][1] for v in rel.values()))
    nan = [str(d.name) for _, _, d in bat if any(np.isnan(np.load(d / 'B1.npz')[k]).any()
                                                 for k in ('t', 'v', 'cmd', 'q', 'tau', 'act', 'std', 'h_t', 'h_f'))]
    res['K7'] = dict(nan_ckpts=nan, pass_=not nan)
    res['all_pass'] = all(v['pass_'] for v in res.values() if isinstance(v, dict))
    return res


def vmarks(a, label=False, ymax=None):
    """Dashed lines at the milestones; labels 'k 3', 'k 9', 'k 10' just above the axes (9 right- and 10 left-aligned so
    they do not overlap). ymax is unused and kept for the call sites."""
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(a.transData, a.transAxes)
    for k, lab in MARKS:
        a.axvline(k, color=S.INK2, lw=1.0, ls=(0, (4, 3)), zorder=0)
        if label:
            a.text(k + (0.2 if k == 10 else -0.2 if k == 9 else 0), 1.005, f'k {k}', transform=tr, va='bottom',
                   ha='left' if k == 10 else 'right' if k == 9 else 'center', fontsize=7.5, color=S.INK2)


def fig_emergence(bat, K=21):
    ks = np.arange(K)
    fig, ax = plt.subplots(4, 1, figsize=(9.0, 9.6), sharex=True, gridspec_kw=dict(height_ratios=(1.5, 1, 1, 0.8)))
    for c, (i, name) in enumerate(SEGS):
        ax[0].plot(ks, [rel_err(bat[k][1], i) for k in ks], color=S.SERIES[c], marker='o', ms=3, label=name)
    ax[0].set_yscale('log'); ax[0].set_ylim(0.01, 1.6); vmarks(ax[0], True, 1.5)
    ax[0].set_ylabel('|error| / |command|'); ax[0].legend(ncol=3, loc='lower left', fontsize=7.5)
    ax[0].set_title('(a) Course tracking per segment (log scale; 1 = not moving)', pad=14)
    for c, (i, name) in enumerate(((1, 'forward 0.5 m/s'), (3, 'turn 0.8 rad/s'))):
        y = [np.nan if S.seg(bat[k][1], i)['gait'] is None else S.seg(bat[k][1], i)['gait']['stride_hz'] for k in ks]
        ax[1].plot(ks, y, color=S.SERIES[[0, 2][c]], marker='o', ms=3, label=name)
    ax[1].set_ylabel('stride frequency (Hz)'); ax[1].legend(ncol=2, loc='upper left', fontsize=7.5); vmarks(ax[1])
    ax[1].set_title('(b) Stride frequency (front-left touchdowns; 0 = no touchdown)')
    for j, f in enumerate(FEET):
        ax[2].plot(ks, [S.seg(bat[k][1], 1)['gait']['duty'][j] for k in ks], color=S.FOOT_COLOR[f], marker='o', ms=3, label=f)
    ax[2].set_ylim(0.35, 1.05); ax[2].set_ylabel('duty factor'); ax[2].legend(ncol=4, loc='lower left', fontsize=7.5)
    ax[2].set_title('(c) Duty factor on the forward 0.5 m/s segment (fraction of time in stance)'); vmarks(ax[2])
    ax[3].plot(ks, [S.push_threshold(bat[k][1]) for k in ks], color=S.RUN_COLOR['Cd'], marker='o', ms=3)
    ax[3].set_ylim(0, 50); ax[3].set_ylabel('N s'); vmarks(ax[3])
    ax[3].set_title('(d) Largest lateral push survived in both directions (B2, 10-50 N s)')
    ax[3].set_xticks(ks[::2]); ax[3].set_xticklabels([f'{k}\n{k * EPOCH / 1e6:.1f}' for k in ks[::2]], fontsize=7.5)
    ax[3].set_xlabel('checkpoint k (top) and environment steps in millions (bottom)')
    fig.tight_layout(); save(fig, 'emergence')


def contacts(z, t0, t1):
    t = z['h_t']; m = (t > t0) & (t <= t1)
    return t[m], z['h_f'][m] > B.F_CONTACT


def fig_footfall(bat, ks=(3, 8, 9, 10, 11, 90)):
    wins = ((1, 4.0, 6.0, 'forward 0.5 m/s, 4-6 s'), (3, 11.0, 13.0, 'turn in place 0.8 rad/s, 11-13 s'))
    fig, ax = plt.subplots(len(ks), 2, figsize=(10.0, 0.78 * len(ks) + 0.9), sharex='col', squeeze=False)
    for r, k in enumerate(ks):
        step, s, d = bat[k]; z = np.load(d / 'B1.npz')
        for c, (i, t0, t1, title) in enumerate(wins):
            a = ax[r, c]; tt, st = contacts(z, t0, t1)
            for j, f in enumerate(FEET):
                on = np.flatnonzero(np.diff(np.r_[0, st[:, j].astype(int), 0]))
                for a0, a1 in zip(on[::2], on[1::2]):
                    a.add_patch(Rectangle((tt[a0], 3 - j - 0.38), tt[a1 - 1] - tt[a0] + 0.004, 0.76, color=S.FOOT_COLOR[f], lw=0))
            a.set_xlim(t0, t1); a.set_ylim(-0.6, 3.6); a.set_yticks(range(4)); a.set_yticklabels(FEET[::-1], fontsize=7)
            a.grid(False)
            g = S.seg(s, i)['gait']
            a.text(1.01, 0.5, f'k {k}\n{S.gait_label(g)}', transform=a.transAxes, va='center', fontsize=7.5)
            if r == 0:
                a.set_title(title)
            if c == 0:
                a.set_ylabel(f'{step / 1e6:.1f} M', fontsize=8, rotation=0, ha='right', va='center')
    ax[-1, 0].set_xlabel('time in the course (s)'); ax[-1, 1].set_xlabel('time in the course (s)')
    fig.tight_layout(); save(fig, 'footfall')


def fig_legs(bat, ks=(8, 9, 10, 11, 90)):
    fig, ax = plt.subplots(3, len(ks), figsize=(2.05 * len(ks), 6.6), squeeze=False)
    for c, k in enumerate(ks):
        step, s, d = bat[k]; z = np.load(d / 'B1.npz')
        m = (z['t'] > 4.0) & (z['t'] <= 6.0)
        ax[0, c].plot(z['q'][m, 1], z['q'][m, 2], color=S.RUN_COLOR['Cd'], lw=1.3)
        ax[0, c].plot(0.9, -1.8, 'o', color=S.INK2, ms=4)
        ax[0, c].set_xlim(0.6, 1.4); ax[0, c].set_ylim(-2.3, -1.6); ax[0, c].set_xlabel('thigh (rad)', fontsize=8)
        ax[0, c].set_title(f'k {k}, {step / 1e6:.1f} M', fontsize=9)
        h = (z['h_t'] > 4.0) & (z['h_t'] <= 5.0)
        for j, f in enumerate(FEET):
            ax[1, c].plot(z['h_t'][h], z['h_f'][h, j], color=S.FOOT_COLOR[f], lw=1.0, label=f)
        ax[1, c].set_ylim(0, 160); ax[1, c].set_xlabel('t (s)', fontsize=8)
        ax[2, c].plot(z['t'][m], z['tau'][m, 2], color=S.SERIES[1], lw=1.2)
        ax[2, c].set_ylim(-25, 25); ax[2, c].set_xlabel('t (s)', fontsize=8)
        for a in ax[:, c]:
            a.tick_params(labelsize=7)
    ax[0, 0].set_ylabel('FL calf (rad)'); ax[1, 0].set_ylabel('normal force (N)'); ax[2, 0].set_ylabel('FL calf torque (N m)')
    ax[1, 0].legend(ncol=2, loc='upper left', fontsize=7, handlelength=1.0, columnspacing=0.6)
    fig.suptitle('Forward 0.5 m/s segment: front-left joint cycle over 4-6 s (grey dot: home pose), '
                 'foot normal forces over 4-5 s, front-left calf torque over 4-6 s', x=0.01, ha='left', fontsize=9, fontweight='bold')
    fig.tight_layout(); save(fig, 'legs')


def fig_curve(bat):
    P = S.progress('Cd'); k = np.arange(len(P)); assert [r['step'] for r in P] == [b[0] for b in bat]
    fig, ax = plt.subplots(3, 1, figsize=(9.0, 6.4), sharex=True)
    ax[0].plot(k, [r['eval/episode_reward'] for r in P], color=S.RUN_COLOR['Cd'], marker='o', ms=2.5)
    ax[0].set_title('(a) Training evaluation return (MJX, 128 environments, sampled actions)', pad=14); ax[0].set_ylabel('return')
    ax[1].plot(k, [r['eval/avg_episode_length'] for r in P], color=S.RUN_COLOR['Cd'], marker='o', ms=2.5)
    ax[1].set_title('(b) Episode length (policy steps; 1000 = no fall)'); ax[1].set_ylabel('steps')
    ax[2].plot(k, [r['eval/episode_vel_err_xy'] / r['eval/avg_episode_length'] for r in P], color=S.RUN_COLOR['Cd'], marker='o', ms=2.5)
    ax[2].set_title('(c) Training evaluation speed error per step'); ax[2].set_ylabel('m/s'); ax[2].set_ylim(0, 0.9)
    for i, a in enumerate(ax):
        vmarks(a, i == 0, 44)
    tk = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    ax[2].set_xticks(tk); ax[2].set_xticklabels([f'{x}\n{x * EPOCH / 1e6:.0f}' for x in tk], fontsize=7.5)
    ax[2].set_xlabel('checkpoint k (top) and environment steps in millions (bottom)')
    fig.tight_layout(); save(fig, 'curve')


def heat_ticks(a, n):
    tk = list(range(0, n, 10))
    a.set_xticks(tk); a.set_xticklabels([f'{x}\n{x * EPOCH / 1e6:.0f}' for x in tk], fontsize=7.5)
    a.set_xlabel('checkpoint k (top) and environment steps in millions (bottom)')


def fig_grid(bat):
    cmds = [x['cmd'] for x in bat[0][1]['B3']]; E = np.full((len(cmds), len(bat)), np.nan); falls = 0
    for j, (_, s, _) in enumerate(bat):
        for i, x in enumerate(s['B3']):
            if x['fell_t'] is not None:
                falls += 1; continue
            c = np.array(x['cmd']); mag = np.hypot(c[0], c[1])
            E[i, j] = x['track']['exy'] / mag if mag > 0 else (x['track']['ewz'] / abs(c[2]) if c[2] else x['track']['exy'] / 0.1)
    assert falls == 0, falls
    fig, a = plt.subplots(figsize=(10, 4.9))
    im = a.imshow(E, aspect='auto', cmap=ListedColormap(S.SEQ), norm=LogNorm(0.01, 1.0), interpolation='nearest',
                  extent=(-0.5, len(bat) - 0.5, len(cmds) - 0.5, -0.5))
    lab = [f'vx {c[0]:+.2f}' if c[0] else (f'vy {c[1]:+.1f}' if c[1] else (f'wz {c[2]:+.1f}' if c[2] else 'stand (error / 0.1)'))
           for c in cmds]
    a.set_yticks(range(len(cmds))); a.set_yticklabels(lab, fontsize=7.5); a.grid(False); heat_ticks(a, len(bat))
    cb = fig.colorbar(im, ax=a, fraction=0.025, pad=0.01); cb.set_label('|error| / |command| (log)', fontsize=8)
    a.set_title('B3 command grid: each command held 6 s from the keyframe, error over 2-6 s (no rollout fell)')
    fig.tight_layout(); save(fig, 'grid')
    return E


def fig_terrain(bat):
    keys = []
    for x in bat[0][1]['B4']:
        if (x['kind'], x['level']) not in keys:
            keys.append((x['kind'], x['level']))
    V = np.zeros((len(keys), len(bat))); D = np.zeros_like(V)
    for j, (_, s, _) in enumerate(bat):
        for i, kk in enumerate(keys):
            r = [x for x in s['B4'] if (x['kind'], x['level']) == kk]; assert len(r) == 5
            V[i, j] = sum(x['fell_t'] is None for x in r); D[i, j] = np.mean([x['x'] for x in r])
    lab = [f'rough {k[1] * 100:.0f} cm RMS' if k[0] == 'rough' else (f'slope {k[1]:+d}°' if k[0] == 'slope' else f'step {k[1] * 100:.0f} cm')
           for k in keys]
    fig, ax = plt.subplots(2, 1, figsize=(10, 7.6))
    for a, Z, cl, title, vr in ((ax[0], V, 'rollouts without a fall (of 5)', '(a) Survival, 5 seeds per setting', (0, 5)),
                                (ax[1], D, 'mean base x after 10 s (m)', '(b) Distance made good (commanded 4.5 m: 9 s at 0.5 m/s)', (0, 4.5))):
        cmap = ListedColormap(S.SEQ[::2]) if a is ax[0] else ListedColormap(S.SEQ)
        im = a.imshow(Z, aspect='auto', cmap=cmap, vmin=vr[0] - (0.5 if a is ax[0] else 0), vmax=vr[1] + (0.5 if a is ax[0] else 0),
                      interpolation='nearest', extent=(-0.5, len(bat) - 0.5, len(keys) - 0.5, -0.5))
        a.set_yticks(range(len(keys))); a.set_yticklabels(lab, fontsize=7.5); a.grid(False); heat_ticks(a, len(bat))
        a.set_title(title)
        cb = fig.colorbar(im, ax=a, fraction=0.025, pad=0.01); cb.set_label(cl, fontsize=8)
        if a is ax[0]:
            cb.set_ticks(range(6))
    fig.tight_layout(); save(fig, 'terrain')
    return keys, V, D


def fig_c_cd(bat):
    C = S.battery('C'); cd = {b[0]: b for b in bat}
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    kk = np.arange(len(bat)); kc = [st // EPOCH for st, _, _ in C]
    col = S.RUN_COLOR['C']
    series = ((lambda s: S.seg(s, 1)['track']['exy'], '(a) Course, forward 0.5 m/s: error (m/s, log)'),
              (S.push_threshold, '(b) Push survived, both sides (N s)'),
              (lambda s: 100 * S.terrain_survival(s), '(c) B4 rollouts without a fall (%)'))
    for a, (f, title) in zip(ax, series):
        a.plot(kk, [f(s) for _, s, _ in bat], color=col, lw=1.0, marker='o', ms=2, label='Cd (91 checkpoints)')
        a.plot(kc, [f(s) for _, s, _ in C], ls='none', marker='o', ms=8, mfc='none', mec=col, mew=1.6, label='C (10 checkpoints)')
        a.set_title(title, fontsize=9); a.set_xticks([0, 30, 60, 90])
        a.set_xticklabels([f'{x}\n{x * EPOCH / 1e6:.0f}' for x in (0, 30, 60, 90)], fontsize=7.5); a.set_xlabel('k / steps (M)', fontsize=8)
    ax[0].set_yscale('log'); ax[1].set_ylim(0, 50); ax[2].set_ylim(50, 102); ax[0].legend(loc='upper right', fontsize=7.5)
    fig.tight_layout(); save(fig, 'c_cd')
    return [(st // EPOCH, S.seg(s, 1)['track']['exy'], S.seg(cd[st][1], 1)['track']['exy'], S.push_threshold(s),
             S.push_threshold(cd[st][1]), S.terrain_survival(s), S.terrain_survival(cd[st][1]),
             S.gait_label(S.seg(s, 1)['gait']), S.gait_label(S.seg(cd[st][1], 1)['gait'])) for st, s, _ in C]


def tables(bat, keys, V):
    T = {}
    T['transition'] = [dict(k=k, step=bat[k][0], e05=S.seg(bat[k][1], 1)['track']['exy'], gait05=S.gait_label(S.seg(bat[k][1], 1)['gait']),
                            stride05=S.seg(bat[k][1], 1)['gait']['stride_hz'], duty05=S.seg(bat[k][1], 1)['gait']['duty'],
                            eturn=S.seg(bat[k][1], 3)['track']['ewz'], gait_turn=S.gait_label(S.seg(bat[k][1], 3)['gait']),
                            e10=S.seg(bat[k][1], 2)['track']['exy'], elat=S.seg(bat[k][1], 4)['track']['exy'],
                            eback=S.seg(bat[k][1], 5)['track']['exy'], ewt=S.seg(bat[k][1], 6)['track']['exy'],
                            standstill=bat[k][1]['B1']['standstill'], push=S.push_threshold(bat[k][1]),
                            terrain=S.terrain_survival(bat[k][1]), std=bat[k][1]['B1']['std'], act_abs=bat[k][1]['B1']['act_abs'],
                            slip05=S.seg(bat[k][1], 1)['gait']['slip'], clear05=S.seg(bat[k][1], 1)['gait']['clear'],
                            chatter=bat[k][1]['B1']['chatter'], sat=bat[k][1]['B1']['sat'], other=bat[k][1]['B1']['other_frac'])
                       for k in list(range(0, 15)) + [20, 45, 90]]
    # first checkpoint at which each segment's |error| / |command| drops below 0.2 and stays below for 3 checkpoints
    first = {}
    for i, name in SEGS:
        y = [rel_err(s, i) for _, s, _ in bat]
        first[name] = next(k for k in range(len(y) - 2) if all(v < 0.2 for v in y[k:k + 3]))
    T['first_below_20pct'] = first
    T['falls'] = dict(B1=sum(s['B1']['fell_t'] is not None for _, s, _ in bat),
                      B3=sum(x['fell_t'] is not None for _, s, _ in bat for x in s['B3']),
                      B5=sum(x['fell_t'] is not None for _, s, _ in bat for x in s['B5']),
                      B5_set_on=sorted({s.get('B5_friction_set_on') for _, s, _ in bat}),
                      B4_version=sorted({s.get('B4_terrain_version') for _, s, _ in bat}))
    cases = json.loads((ROOT / 'runs/Cd/failures.json').read_text()); byc = {}
    for c in cases:
        byc.setdefault((c['test'], c['case']), []).append(c)
    allfail = {}
    for k, (_, s, _) in enumerate(bat):
        for p in s['B2']:
            if p['fell_t'] is not None:
                allfail.setdefault(('B2', f'push {p["J"]:+.0f} N s'), []).append(k)
        for x in s['B4']:
            if x['fell_t'] is not None:
                allfail.setdefault(('B4', f'{x["kind"]} {x["level"]} seed {x["seed"]}'), []).append(k)
    T['failure_cases'] = [dict(test=t, case=c, n=len(v), first=v[0], last=v[-1], json_n=byc[(t, c)][0]['n_failing_ckpts'],
                               json_ks=[x['k'] for x in byc[(t, c)]]) for (t, c), v in sorted(allfail.items())]
    T['failure_entries'] = len(cases); T['failure_cases_n'] = len(byc)
    order = sorted(cases, key=lambda c: (c['test'] != 'B1', -c['n_failing_ckpts'], c['case'], c['k']))[:12]
    T['failure_video_tiles'] = [(c['test'], c['case'], c['k'], c['step']) for c in order]
    T['b4_by_k'] = {k: {f'{kk[0]} {kk[1]}': int(5 - V[i, k]) for i, kk in enumerate(keys) if V[i, k] < 5} for k in (9, 10, 11, 90)}
    T['b2_k'] = {k: [(p['J'], p['fell_t']) for p in bat[k][1]['B2']] for k in (0, 5, 6, 9, 10, 90)}
    T['b4_slope_k10'] = [(x['level'], x['seed'], x['fell_t'], x['x'], x['other']) for x in bat[10][1]['B4'] if x['kind'] == 'slope' and x['level'] < 0]
    drag = {}
    for k in (8, 9, 10):
        z = np.load(bat[k][2] / 'B1.npz'); m = (z['h_t'] > 3.0) & (z['h_t'] <= 6.0)
        drag[k] = dict(rl_force_min=float(z['h_f'][m, 2].min()), rl_foot_dx=float(z['h_fp'][m][-1, 2, 0] - z['h_fp'][m][0, 2, 0]),
                       base_dx=float(z['h_qpos'][m][-1, 0] - z['h_qpos'][m][0, 0]))
    T['rl_drag_3_6s'] = drag
    T['slip_range_k10_90'] = [min(S.seg(s, 1)['gait']['slip'] for _, s, _ in bat[10:]), max(S.seg(s, 1)['gait']['slip'] for _, s, _ in bat[10:])]
    T['chatter_max'] = max(s['B1']['chatter'] for _, s, _ in bat); T['sat_max'] = max(s['B1']['sat'] for _, s, _ in bat)
    T['other_max'] = max(s['B1']['other_frac'] for _, s, _ in bat)
    T['push_counts'] = {str(v): sum(S.push_threshold(s) == v for _, s, _ in bat) for v in (10.0, 20.0, 30.0, 40.0)}
    T['terrain_final'] = S.terrain_survival(bat[90][1])
    P = S.progress('Cd')
    T['curve'] = {k: dict(ret=P[k]['eval/episode_reward'], len=P[k]['eval/avg_episode_length'],
                          err=P[k]['eval/episode_vel_err_xy'] / P[k]['eval/avg_episode_length'],
                          lin=P[k]['eval/episode_reward/tracking_lin_vel'], pose=P[k]['eval/episode_reward/pose'])
                  for k in (0, 3, 8, 9, 10, 20, 90)}
    return T


def main():
    bat = S.battery('Cd')
    res = smoke(bat)
    print(json.dumps(res, indent=1, default=float))
    out = dict(smoke=res)
    if not res['all_pass']:
        (OUT / 'dynamics_checks.json').write_text(json.dumps(out, indent=1, default=float)); print('SMOKE FAIL'); sys.exit(1)
    print('SMOKE PASS')
    if '--smoke' in sys.argv:
        (OUT / 'dynamics_checks.json').write_text(json.dumps(out, indent=1, default=float)); return
    fig_emergence(bat); fig_footfall(bat); fig_legs(bat); fig_curve(bat)
    fig_grid(bat); keys, V, D = fig_terrain(bat)
    out['c_cd'] = fig_c_cd(bat); out['tables'] = tables(bat, keys, V)
    (OUT / 'dynamics_checks.json').write_text(json.dumps(out, indent=1, default=float))
    print('figures and dynamics_checks.json written')


if __name__ == '__main__':
    main()
