"""Step 5 figures for one policy, on CPU MuJoCo (repo scene.xml) through module 16's rollout:
  tracking   the 10 fixed commands chained into one 40 s profile (module 16's rate limiter): commanded vs actual vx, vy, wz
  gait       foot contact (normal force > 1 N, from mj_contactForce) for the steady part of 0.5 m/s forward; duty factors
  torque     joint torques against the actuator limits, mechanical power sum(tau * qdot) (positive part and total |.|)
  stand      base height while commanded to stand (D2 reversal check), the same for module 09 in the same harness
  sweep      friction sweep and push results from runs/<name>/eval_*.json, next to module 16's results.json
  video      the 40 s profile is too long for one video (<= 25 s): 20 s of it, plus a 12 s CPU sim-to-sim clip
Writes figures/step5_<name>_*.png|svg, media/step5_<name>_*.mp4|gif, runs/<name>/analyse.json.
usage: .venv-eval/bin/python analyse.py runs/<name>/final.npz"""
import json, os, pathlib, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); from paths import MODULES  # noqa: E402
M16 = MODULES / 'm16_learning'
for p in (HERE, MODULES, M16, MODULES / 'm09_locomotion'):
    sys.path.insert(0, str(p))
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location('validate_m16', M16 / 'validate.py')
V16 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(V16)
import learning as Lr  # noqa: E402
import sim  # noqa: E402
import figstyle as fs  # noqa: E402
import policy_np  # noqa: E402

FEET = ('FL', 'FR', 'RL', 'RR')


class Recorder:
    """on_step callback (every 2 ms physics step): time, qpos, foot normal forces, actuator torques, joint rates."""

    def __init__(self, m):
        self.m = m; self.feet = [m.geom(f).id for f in FEET]; self.rows = []; self.Q = []
        self.act = sim.index(m).act; self.f6 = np.zeros(6)

    def __call__(self, m, d):
        fz = np.zeros(4)
        for i in range(d.ncon):
            c = d.contact[i]
            for j, g in enumerate(self.feet):
                if c.geom1 == g or c.geom2 == g:
                    mujoco.mj_contactForce(m, d, i, self.f6); fz[j] += abs(self.f6[0])
        tau = d.actuator_force[self.act].copy(); qd = d.qvel[6:18].copy()
        self.rows.append(np.concatenate([[d.time, d.qpos[2]], fz, tau, qd])); self.Q.append(d.qpos.copy())

    def arr(self):
        a = np.array(self.rows)
        return dict(t=a[:, 0], z=a[:, 1], fz=a[:, 2:6], tau=a[:, 6:18], qd=a[:, 18:30], Q=np.array(self.Q))


def run(m, d, spec_or_ctrl, cmds, seg=4.0, expert=False):
    rec = Recorder(m)
    cmd_fn = Lr.rate_limited([(seg, c) for c in cmds])
    if expert:
        ep = Lr.rollout(m, d, None, cmd_fn, seg * len(cmds), expert=Lr.Expert(m, 'm09'), on_step=rec)
    else:
        ep = Lr.rollout(m, d, spec_or_ctrl, cmd_fn, seg * len(cmds), on_step=rec)
    return ep, rec.arr()


def main():
    npz = pathlib.Path(sys.argv[1]); name = npz.parent.name; tag = f'step5_{name}'
    m, d = sim.load(); out = dict(policy=str(npz))
    cmds = V16.EVAL_CMDS
    pol = policy_np.HarnessController(npz, d)
    ep, R = run(m, d, pol, cmds)
    ep9, R9 = run(m, d, None, cmds, expert=True)
    out['profile'] = dict(fallen=bool(ep['fallen']), duration=float(ep['duration']),
                          m09_fallen=bool(ep9['fallen']), m09_duration=float(ep9['duration']))

    # ---- tracking figure
    fig, ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    for i, (lab, unit) in enumerate((('vx', 'm/s'), ('vy', 'm/s'), ('yaw rate', 'rad/s'))):
        ax[i].plot(ep['t'], ep['cmd'][:, i], color=fs.C['gt'], lw=2, label='command (rate limited)')
        ax[i].plot(ep['t'], ep['vel'][:, i], color=fs.C['est'], lw=0.9, label=f'PPO {name}')
        ax[i].plot(ep9['t'], ep9['vel'][:, i], color=fs.C['plan'], lw=0.7, alpha=0.7, label='module 09')
        ax[i].set_ylabel(f'{lab} ({unit})')
        for k in range(1, len(cmds)):
            ax[i].axvline(4 * k, color=fs.C['grid'], lw=0.6)
    ax[0].legend(fontsize=7, ncol=3); ax[2].set_xlabel('time (s); the 10 fixed commands, 4 s each, chained')
    ax[0].set_title('Commanded against measured velocity (heading frame), CPU MuJoCo, repo scene.xml')
    fs.save(fig, HERE / 'figures' / f'{tag}_tracking')
    # per-segment means over the last 2 s (module 16's statistic, but in one chained run: no reset between commands)
    seg_rows = []
    for k, c in enumerate(cmds):
        w = (ep['t'] >= 4 * k + 2) & (ep['t'] < 4 * k + 4)
        if w.sum():
            v = ep['vel'][w].mean(0); seg_rows.append(dict(cmd=c, vx=v[0], vy=v[1], wz=v[2],
                                                          exy=float(np.hypot(v[0] - c[0], v[1] - c[1])), ewz=float(abs(v[2] - c[2]))))
    out['chained_segments'] = seg_rows

    # ---- gait diagram: 0.5 m/s forward is command index 2 (t 8 to 12 s); steady part 10 to 12 s
    w = (R['t'] >= 10) & (R['t'] < 12); con = R['fz'][w] > 1.0
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.5), gridspec_kw=dict(height_ratios=[1.2, 1]))
    for j in range(4):
        tt = R['t'][w]; on = con[:, j]
        ax[0].fill_between(tt, j - 0.4, j + 0.4, where=on, color=fs.C['est'], step='mid', lw=0)
    ax[0].set_yticks(range(4), FEET); ax[0].set_title(f'Foot contact (normal force > 1 N), PPO {name}, command 0.5 m/s forward, 10 to 12 s')
    duty = con.mean(0); out['duty_factor'] = dict(zip(FEET, duty.tolist()))
    # contact-phase relations: lag of max cross-correlation between FL and the other feet, as a fraction of the stride
    c0 = con[:, 0].astype(float) - con[:, 0].mean()
    f = np.fft.rfft(c0); freqs = np.fft.rfftfreq(len(c0), d=float(np.median(np.diff(R['t']))))
    f_step = float(freqs[1 + np.argmax(np.abs(f[1:]))]) if len(f) > 1 and con[:, 0].std() > 0 else float('nan')  # no lift-off: undefined
    out['stride_hz'] = f_step
    ax[1].plot(R['t'][w], R['fz'][w], lw=0.8); ax[1].legend(FEET, fontsize=7, ncol=4); ax[1].set_ylabel('normal force (N)')
    ax[1].set_xlabel('time (s)')
    fs.save(fig, HERE / 'figures' / f'{tag}_gait')

    # ---- torque and power
    lo, hi = m.actuator_ctrlrange[sim.index(m).act].T
    P = (R['tau'] * R['qd']).sum(1); Pabs = np.abs(R['tau'] * R['qd']).sum(1)
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    names = [f'{l}_{j}' for l in FEET for j in ('hip', 'thigh', 'calf')]
    ax[0].boxplot([R['tau'][:, i] for i in range(12)], showfliers=False, tick_labels=names)
    ax[0].scatter(range(1, 13), hi, marker='_', s=200, color=fs.C['bad'], label='limit'); ax[0].scatter(range(1, 13), lo, marker='_', s=200, color=fs.C['bad'])
    ax[0].tick_params(axis='x', rotation=90, labelsize=6); ax[0].set_ylabel('torque (N m)'); ax[0].legend(fontsize=7)
    ax[0].set_title('joint torque over the 40 s profile')
    ax[1].plot(R['t'], Pabs, lw=0.5, color=fs.C['est'], label='sum |tau qdot|'); ax[1].plot(R['t'], P, lw=0.5, color=fs.C['plan'], label='sum tau qdot')
    ax[1].set_xlabel('time (s)'); ax[1].set_ylabel('mechanical power (W)'); ax[1].legend(fontsize=7); ax[1].set_title('mechanical power')
    sat = (np.abs(R['tau'] - np.clip(R['tau'], lo, hi)) > 1e-6) | (np.abs(R['tau']) >= np.minimum(np.abs(lo), hi) - 1e-3)
    ax[2].bar(range(12), sat.mean(0) * 100, color=fs.C['est']); ax[2].set_xticks(range(12), names, rotation=90, fontsize=6)
    ax[2].set_ylabel('% of time at the limit'); ax[2].set_title('torque saturation')
    fs.save(fig, HERE / 'figures' / f'{tag}_torque_power')
    v_mean = np.array([r['vx'] for r in seg_rows])
    out['power'] = dict(mean_abs_W=float(Pabs.mean()), mean_pos_W=float(np.clip((R['tau'] * R['qd']), 0, None).sum(1).mean()),
                        p95_abs_W=float(np.percentile(Pabs, 95)), sat_frac_max=float(sat.mean(0).max()),
                        tau_abs_max=np.abs(R['tau']).max(0).tolist())
    # cost of transport at 0.5 and 0.8 m/s segments (steady last 2 s): mean |power| / (m g v)
    mg = float(m.body_subtreemass[1]) * 9.81; cot = {}
    for k in (2, 3):
        w = (R['t'] >= 4 * k + 2) & (R['t'] < 4 * k + 4)
        if w.sum() and k < len(seg_rows):
            cot[str(cmds[k][0])] = float(Pabs[w].mean() / (mg * max(seg_rows[k]['vx'], 1e-3)))
    out['cost_of_transport_abs'] = cot
    # the same for module 09 on the same chained profile, same process (comparison, not a threshold)
    P9 = np.abs(R9['tau'] * R9['qd']).sum(1); cot9 = {}
    seg9 = {k: ep9['vel'][(ep9['t'] >= 4 * k + 2) & (ep9['t'] < 4 * k + 4)].mean(0)[0] for k in (2, 3)}
    for k in (2, 3):
        w = (R9['t'] >= 4 * k + 2) & (R9['t'] < 4 * k + 4)
        cot9[str(cmds[k][0])] = float(P9[w].mean() / (mg * max(seg9[k], 1e-3)))
    out['m09_power'] = dict(mean_abs_W=float(P9.mean()), p95_abs_W=float(np.percentile(P9, 95)), cost_of_transport_abs=cot9,
                            tau_abs_max=np.abs(R9['tau']).max(0).tolist())

    # ---- standing height (D2): command 0 segment, last 2 s, policy vs module 09 vs keyframe/settled
    w = (R['t'] >= 2) & (R['t'] < 4); w9 = (R9['t'] >= 2) & (R9['t'] < 4)
    out['stand'] = dict(z_policy=float(R['z'][w].mean()), z_m09=float(R9['z'][w9].mean()), z_keyframe=float(m.key_qpos[0][2]),
                        z_settled_start=float(R['z'][0]))

    # ---- sweep and pushes from evaluate.py outputs, if present
    r16 = json.loads((M16 / 'results.json').read_text())
    for f in sorted(npz.parent.glob('eval_*.json')):
        e = json.loads(f.read_text())
        if 'sweep' in e:
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
            mus = [str(x) for x in V16.MUS]
            ax[0].plot(V16.MUS, [e['sweep'][u]['falls'] for u in mus], 'o-', color=fs.C['est'], label=f'PPO {name}')
            for key, lab, col in (('m09', 'module 09', fs.C['plan']), ('m09_cem', 'module 09 + CEM', fs.C['est2']),
                                  ('dagger', 'DAgger', fs.C['gt'])):
                sw = r16.get('sweep', {}).get(key)
                if sw:
                    ax[0].plot(V16.MUS, [sw[u]['falls'] for u in mus], 's--', color=col, alpha=0.8, label=lab)
                    ax[1].plot(V16.MUS, [sw[u]['exy_mean'] for u in mus], 's--', color=col, alpha=0.8, label=lab)
            ax[1].plot(V16.MUS, [e['sweep'][u]['exy_mean'] for u in mus], 'o-', color=fs.C['est'], label=f'PPO {name}')
            ax[0].set_xlabel('foot friction mu (nominal 0.8)'); ax[0].set_ylabel('falls of 3'); ax[0].legend(fontsize=7)
            ax[1].set_xlabel('foot friction mu'); ax[1].set_ylabel('mean speed error (m/s), non-fallen'); ax[1].set_yscale('log')
            ax[0].set_title('Friction sweep: falls'); ax[1].set_title('Friction sweep: tracking')
            fs.save(fig, HERE / 'figures' / f'{tag}_friction_sweep')
        if 'pushes' in e:
            P_ = e['pushes']; J = sorted({abs(p['impulse_Ns']) for p in P_})
            fig, ax = plt.subplots(figsize=(6.4, 3.4))
            for s, col in ((1, fs.C['est']), (-1, fs.C['plan'])):
                ax.plot(J, [np.mean([p['fallen'] for p in P_ if p['impulse_Ns'] == s * j or (j == 0 and p['impulse_Ns'] == 0)]) for j in J],
                        'o-', color=col, label=f'push {"+" if s > 0 else "-"}y')
            ax.set_xlabel('lateral impulse (N s) at t = 2 s, walking 0.5 m/s'); ax.set_ylabel('fell'); ax.legend(fontsize=7)
            ax.set_title(f'Push recovery, PPO {name}'); fs.save(fig, HERE / 'figures' / f'{tag}_push')

    # ---- video: first 20 s of the chained profile. .venv-eval has no ffmpeg (MODULE_SPEC: install nothing there), so
    # the trajectory is saved and render_saved.py (in .venv-rl, no JAX imported) makes the MP4 and GIF.
    n20 = int(np.searchsorted(R['t'], 20.0))
    cmd_fn = Lr.rate_limited([(4.0, c) for c in cmds])
    np.savez(npz.parent / 'profile_traj.npz', Q=R['Q'][:n20], t=R['t'][:n20], cmd=np.array([cmd_fn(t) for t in R['t'][:n20]]),
             title=f'PPO {name}', out=str(HERE / 'media' / f'{tag}_profile'))
    (npz.parent / 'analyse.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ('chained_segments',)}, default=float)[:1500])


if __name__ == '__main__':
    main()
