"""Extension steps (PREREG addendum 1): forward/backward, lateral, turning in place, turning while walking, on CPU MuJoCo
through module 16's rollout (repo scene.xml). For each axis: steady velocity (mean of the last 2 s of 4 s) against the
command, falls, and the usable range (contiguous around 0, no fall, error <= max(0.05, 0.2 |command|)).
Known answer before the sweep: the same code on module 09 at (0.5, 0, 0) must give module 16's fixed-command error for that
command (0.0025 m/s, results.json m09_eval rows[2]) to 1e-6.
usage: .venv-eval/bin/python extend.py runs/<name>/final.npz"""
import json, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as EV  # noqa: E402
V16, Lr, sim = EV.V16, EV.Lr, EV.sim
from paths import MODULES  # noqa: E402
sys.path.insert(0, str(MODULES)); import figstyle as fs  # noqa: E402


def steady(m, d, spec, cmd, dur=4.0, win=2.0, log_xy=False):
    xy = []
    on = (lambda m_, d_: xy.append((d_.time, d_.qpos[0], d_.qpos[1]))) if log_xy else None
    if spec is None:
        ep = Lr.rollout(m, d, None, Lr.rate_limited([(dur, cmd)]), dur, expert=Lr.Expert(m, 'm09'), on_step=on)
    else:
        ep = Lr.rollout(m, d, spec['net'], Lr.rate_limited([(dur, cmd)]), dur, on_step=on)
    if ep['fallen']:
        return dict(cmd=list(cmd), fallen=True, t_fall=float(ep['duration'])), np.array(xy)
    w = ep['t'] >= dur - win; v = ep['vel'][w].mean(0)
    return dict(cmd=list(cmd), fallen=False, vx=float(v[0]), vy=float(v[1]), wz=float(v[2])), np.array(xy)


def usable(rows, axis):
    key = ('vx', 'vy', 'wz')[axis]; ok = {}
    for r in rows:
        c = r['cmd'][axis]
        ok[round(c, 3)] = (not r['fallen']) and abs(r[key] - c) <= max(0.05, 0.2 * abs(c))
    cs = sorted(ok); lo = hi = 0.0
    for c in [c for c in cs if c > 0]:
        if not ok[c]:
            break
        hi = c
    for c in sorted([c for c in cs if c < 0], reverse=True):
        if not ok[c]:
            break
        lo = c
    return [lo, hi]


def main():
    npz = pathlib.Path(sys.argv[1]); name = npz.parent.name
    m, d = sim.load(); r16 = json.loads((MODULES / 'm16_learning' / 'results.json').read_text())
    ka, _ = steady(m, d, None, (0.5, 0.0, 0.0))
    ka_err = float(np.hypot(ka['vx'] - 0.5, ka['vy'])); ka_ref = r16['m09_eval']['rows'][2][1]
    out = dict(policy=str(npz), known_answer=dict(measured=ka_err, module16=ka_ref, pass_=bool(abs(ka_err - ka_ref) < 1e-6)))
    print('known answer', out['known_answer'], flush=True)
    spec = EV.spec_for(npz, d)
    axes = dict(E1=(0, np.round(np.arange(-1.0, 1.51, 0.1), 2)), E2=(1, np.round(np.arange(-0.8, 0.81, 0.1), 2)),
                E3=(2, np.round(np.arange(-1.2, 1.21, 0.2), 2)))
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for j, (eid, (axis, vals)) in enumerate(axes.items()):
        rows = []
        for v in vals:
            c = [0.0, 0.0, 0.0]; c[axis] = float(v); rows.append(steady(m, d, spec, tuple(c))[0])
        out[eid] = dict(rows=rows, usable=usable(rows, axis), falls=int(sum(r['fallen'] for r in rows)))
        key = ('vx', 'vy', 'wz')[axis]
        ok = [r for r in rows if not r['fallen']]
        ax[j].plot(vals, vals, color=fs.C['gt'], lw=1.5, label='command')
        ax[j].fill_between(vals, vals - np.maximum(0.05, 0.2 * np.abs(vals)), vals + np.maximum(0.05, 0.2 * np.abs(vals)),
                           color=fs.C['gt'], alpha=0.15, label='usable band')
        ax[j].plot([r['cmd'][axis] for r in ok], [r[key] for r in ok], 'o-', color=fs.C['est'], ms=3, label=f'PPO {name}')
        fl = [r['cmd'][axis] for r in rows if r['fallen']]
        if fl:
            ax[j].plot(fl, fl, 'x', color=fs.C['bad'], ms=8, label='fell')
        u = out[eid]['usable']; ax[j].axvspan(u[0], u[1], color=fs.C['good'], alpha=0.08)
        unit = 'rad/s' if axis == 2 else 'm/s'
        ax[j].set_xlabel(f'commanded {key} ({unit})'); ax[j].set_ylabel(f'measured {key} ({unit})')
        ax[j].set_title(f'{eid}: usable {u[0]:+.1f} to {u[1]:+.1f} {unit}'); ax[j].legend(fontsize=6.5)
        print(eid, 'usable', out[eid]['usable'], 'falls', out[eid]['falls'], flush=True)
    # E4 turning while walking: xy paths
    e4 = []
    for vx in (0.3, 0.6, 0.9):
        for wz in (-1.0, -0.5, 0.5, 1.0):
            r, xy = steady(m, d, spec, (vx, 0.0, wz), dur=8.0, win=4.0, log_xy=True)
            if not r['fallen']:
                r['radius_cmd'] = vx / abs(wz); r['radius_meas'] = float(np.hypot(r['vx'], r['vy']) / max(abs(r['wz']), 1e-6))
            e4.append(r)
            ax[3].plot(xy[::25, 1] - xy[0, 1], xy[::25, 2] - xy[0, 2], lw=1,
                       color=plt.cm.viridis((vx - 0.3) / 0.6), alpha=0.9 if wz > 0 else 0.6, ls='-' if abs(wz) > 0.7 else '--')
    out['E4'] = dict(rows=e4, falls=int(sum(r['fallen'] for r in e4)))
    ax[3].set_aspect('equal'); ax[3].set_xlabel('x (m)'); ax[3].set_ylabel('y (m)')
    ax[3].set_title('E4: walk and turn, 8 s (colour: vx 0.3 to 0.9; dashed |wz| 0.5)')
    fs.save(fig, HERE / 'figures' / f'step7_{name}_extensions')
    (npz.parent / 'extend.json').write_text(json.dumps(out, indent=1))
    print('E4', [(r['cmd'], r.get('radius_cmd'), round(r.get('radius_meas', float('nan')), 3), r['fallen']) for r in e4])


if __name__ == '__main__':
    main()
