"""Two single-panel figures for the overview page, sized for its half-width panels:
  figures/site/index_speed_error.svg  training-evaluation speed error per step against environment steps, runs A, A3, B, C, D
  figures/site/index_footfall.svg     run C's final policy, foot contacts over 1.5 s of the 1.0 m/s course segment
Smoke checks (--smoke runs them alone; the figures are drawn only if all pass), known answers written before running:
  K1 A3's speed error per step at its first 5 evaluations equals DECISIONS D10 (0.807, 0.193, 0.103, 0.096, 0.087; 3 dp)
  K2 the stride frequency read from the contact onsets in the plotted window is within 5 % of the battery's stride_hz for
     the 1.0 m/s segment (summary.json, an independent computation over the whole segment)
  K3 contact means normal force above battery.F_CONTACT (1 N): the threshold is read from battery.py, not restated
usage: .venv-eval/bin/python site/figscripts/index.py [--smoke]"""
import json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dynamics')); sys.path.insert(0, str(ROOT))
import style as S, battery as B  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / 'figures' / 'site'
RUNS = ('A', 'A3', 'B', 'C', 'D')
C_FINAL = ROOT / 'runs' / 'C' / 'battery' / 'ckpt_00206438400'
WIN = (8.0, 9.5)                      # s, inside the vx 1.0 segment (6 to 10 s of the course)


def err_rows(run):
    return [(r['step'], r['eval/episode_vel_err_xy'] / r['eval/avg_episode_length']) for r in S.progress(run)]


def contacts():
    z = np.load(C_FINAL / 'B1.npz'); t = z['h_t']; f = z['h_f']
    return t, f > B.F_CONTACT


def smoke():
    res = {}
    got = [round(e, 3) for _, e in err_rows('A3')[:5]]
    res['K1'] = dict(got=got, want=[0.807, 0.193, 0.103, 0.096, 0.087]); res['K1']['pass_'] = got == res['K1']['want']
    t, c = contacts(); m = (t >= 6.5) & (t < 10.0)                  # whole segment minus the first 0.5 s of transition
    on = [np.flatnonzero(np.diff(c[m, i].astype(int)) == 1) for i in range(4)]
    dt = float(np.median(np.diff(t[m])))
    hz = float(np.mean([1.0 / (np.median(np.diff(o)) * dt) for o in on if len(o) > 2]))
    seg = json.loads((C_FINAL / 'summary.json').read_text())['B1']['segments'][2]
    res['K2'] = dict(onset_hz=hz, battery_hz=seg['gait']['stride_hz'], cmd=seg['cmd'],
                     pass_=abs(hz / seg['gait']['stride_hz'] - 1) < 0.05)
    res['K3'] = dict(F_CONTACT=B.F_CONTACT, pass_=B.F_CONTACT == 1.0)
    res['all_pass'] = all(v['pass_'] for v in res.values() if isinstance(v, dict))
    return res


def draw():
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    for run in RUNS:
        r = err_rows(run)
        ax.plot([s / 1e6 for s, _ in r], [e for _, e in r], color=S.RUN_COLOR[run], marker='o', ms=3, lw=2, label=run)
    ax.set_xlabel('environment steps (M)'); ax.set_ylabel('speed error per step (m/s)')
    ax.set_ylim(0, 0.9); ax.legend(ncol=5, loc='upper right', frameon=False, fontsize=8, handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(); fig.savefig(OUT / 'index_speed_error.svg'); fig.savefig(OUT / 'index_speed_error.png', dpi=200)
    plt.close(fig)
    t, c = contacts(); m = (t >= WIN[0]) & (t <= WIN[1]); tt = t[m] - WIN[0]
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    names = ('FL', 'FR', 'RL', 'RR')
    for i, n in enumerate(names):
        y = 3 - i; on = c[m, i].astype(int); d = np.diff(np.r_[0, on, 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            ax.add_patch(plt.Rectangle((tt[a], y - 0.32), tt[min(b, len(tt) - 1)] - tt[a], 0.64, color=S.FOOT_COLOR[n], lw=0))
    ax.set_yticks([3, 2, 1, 0], names); ax.set_ylim(-0.6, 3.6); ax.set_xlim(0, WIN[1] - WIN[0])
    ax.set_xlabel('time (s), command vx 1.0 m/s'); ax.grid(axis='y', visible=False); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / 'index_footfall.svg'); fig.savefig(OUT / 'index_footfall.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    r = smoke(); print(json.dumps(r, indent=1, default=float))
    (OUT / 'index_checks.json').write_text(json.dumps(r, indent=1, default=float))
    if not r['all_pass']:
        sys.exit('smoke FAIL')
    if '--smoke' not in sys.argv:
        draw(); print('drawn')
