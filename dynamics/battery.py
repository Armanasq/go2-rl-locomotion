"""Evaluation battery for learning dynamics (PREREG addendum 5): one checkpoint, CPU MuJoCo, repository scene, deterministic
actions, the same physics loop as policy_np / video_checkpoints (policy every 20 ms, PD torque every 4 ms, 2 ms steps).

Logged per rollout:
  every policy step (50 Hz): time, command, body velocity, yaw rate, base position, roll/pitch, height above the ground,
                             action (tanh mean), policy std (softplus + 0.001, brax NormalTanhDistribution), joint angles,
                             joint speeds, torques, contacts of non-foot bodies with the ground;
  every PD tick (250 Hz):    foot contact flags and normal forces, foot positions (for footfalls, slip, clearance), qpos.
Tests: B1 course, B2 pushes, B3 command grid, B4 unseen terrain, B5 friction (see PREREG addendum 5).

usage: .venv-eval/bin/python dynamics/battery.py <ckpt.npz> <out_dir> [tests=B1,B2,B3,B4,B5]"""
import json, os, pathlib, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
import mujoco
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import go2_model, policy_np  # noqa: E402
import terrain as TR  # noqa: E402

FEET = ('FL', 'FR', 'RL', 'RR')
F_CONTACT = 1.0          # N: a foot is in stance when its normal force exceeds this
FALL_Z, FALL_TILT = 0.15, 60.0

# B1: 26 s course, no reset (duration s, (vx, vy, wz))
COURSE = [(2.0, (0, 0, 0)), (4.0, (0.5, 0, 0)), (4.0, (1.0, 0, 0)), (3.0, (0, 0, 0.8)), (3.0, (0, 0.4, 0)),
          (3.0, (-0.5, 0, 0)), (4.0, (0.5, 0, 0.5)), (3.0, (0, 0, 0))]
PUSHES = (10.0, 20.0, 30.0, 40.0, 50.0)
GRID = ([(vx, 0, 0) for vx in np.arange(-1.0, 1.501, 0.25)] + [(0, vy, 0) for vy in (-0.8, -0.4, 0.4, 0.8)]
        + [(0, 0, wz) for wz in (-1.2, -0.4, 0.4, 1.2)])
TERRAINS = ([('rough', h) for h in (0.01, 0.02, 0.03, 0.04)] + [('slope', s) for s in (5, 10, 15, -5, -10, -15)]
            + [('step', h) for h in (0.03, 0.06, 0.09)])
FRICTIONS = (0.25, 0.5, 1.0)


class Policy(policy_np.NumpyPolicy):
    def full(self, obs):
        h = (np.asarray(obs, np.float64) - self.mean) / self.std
        for i in range(3):
            z = h @ self.W[i] + self.b[i]; h = z / (1.0 + np.exp(-z))
        y = h @ self.W[3] + self.b[3]
        return np.tanh(y[:12]), np.logaddexp(0.0, y[12:]) + 0.001


def sched_fn(segments):
    ends = np.cumsum([s[0] for s in segments])
    def f(t):
        i = min(int(np.searchsorted(ends, t, side='right')), len(segments) - 1)
        return np.array(segments[i][1], float)
    return f, float(ends[-1])


def rollout(m, pi, cmd_fn, T, push=None, hi=False, ground=None):
    """push = (t, impulse N s, direction ±1) as a velocity kick on the base (evaluate.push_test's definition).
    ground(x, y) -> terrain height (None: flat at 0). Returns a dict of arrays; the episode ends at a fall."""
    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); pi.reset_obs()
    if ground is not None:
        d.qpos[2] += ground(0.0, 0.0)
    mujoco.mj_forward(m, d)
    lo, hi_ = m.actuator_ctrlrange.T
    mass = float(m.body_subtreemass[1])
    feet = np.array([m.geom(f).id for f in FEET])
    gnd = {i for i in range(m.ngeom) if m.geom_bodyid[i] == 0 and m.geom_contype[i] | m.geom_conaffinity[i]}
    n_ctrl = round(pi.ctrl_dt / pi.pd_dt); n_hold = round(pi.pd_dt / m.opt.timestep)
    a = np.zeros(12); L = {k: [] for k in ('t', 'cmd', 'v', 'wz', 'pos', 'rp', 'hgt', 'act', 'std', 'q', 'dq', 'tau', 'other')}
    H = {k: [] for k in ('t', 'f', 'fp', 'qpos')}
    f6 = np.zeros(6); pushed = False; fell_t = None
    for k in range(round(T / pi.ctrl_dt)):
        cmd = cmd_fn(d.time)
        a, std = pi.full(pi.obs(d, a, cmd)); tgt = policy_np.Q_HOME + pi.scale * a
        taus = []
        for _ in range(n_ctrl):
            tau = np.clip(pi.kp * (tgt - d.qpos[7:]) - pi.kd * d.qvel[6:], lo, hi_); d.ctrl[:] = tau; taus.append(tau)
            for _ in range(n_hold):
                if push is not None and not pushed and d.time >= push[0]:
                    d.qvel[1] += push[2] * push[1] / mass; pushed = True
                mujoco.mj_step(m, d)
            if hi:
                fn = np.zeros(4)
                for i in range(d.ncon):
                    c = d.contact[i]; g = {c.geom1, c.geom2}
                    for j, fg in enumerate(feet):
                        if fg in g and g & gnd:
                            mujoco.mj_contactForce(m, d, i, f6); fn[j] += f6[0]
                H['t'].append(d.time); H['f'].append(fn); H['fp'].append(d.geom_xpos[feet].copy()); H['qpos'].append(d.qpos.copy())
        R = policy_np.quat_R(d.qpos[3:7])
        other = set()
        for i in range(d.ncon):
            c = d.contact[i]; g = {c.geom1, c.geom2}
            if g & gnd and not g & set(feet.tolist()) and c.dist < 0:
                other.add(m.body(m.geom_bodyid[(g - gnd).pop()]).name)
        h0 = ground(d.qpos[0], d.qpos[1]) if ground is not None else 0.0
        L['t'].append(d.time); L['cmd'].append(cmd); L['v'].append((R.T @ d.qvel[:3])[:2]); L['wz'].append(d.qvel[5])
        L['pos'].append(d.qpos[:3].copy()); L['rp'].append((np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1))))
        L['hgt'].append(d.qpos[2] - h0); L['act'].append(a); L['std'].append(std); L['q'].append(d.qpos[7:].copy())
        L['dq'].append(d.qvel[6:].copy()); L['tau'].append(np.mean(taus, 0)); L['other'].append(sorted(other))
        if d.qpos[2] - h0 < FALL_Z or R[2, 2] < np.cos(np.deg2rad(FALL_TILT)):
            fell_t = d.time; break
    out = {k: np.array(v) for k, v in L.items() if k != 'other'}
    out['other'] = L['other']; out['fell_t'] = fell_t; out['T'] = T
    if hi:
        out |= {'h_' + k: np.array(v) for k, v in H.items()}
    return out


def track_err(r, t0, t1):
    """Mean |v - cmd| (m/s, xy) and |wz - cmd| (rad/s) over (t0, t1]; None if the robot fell before t1."""
    if r['fell_t'] is not None and r['fell_t'] <= t1:
        return None
    s = (r['t'] > t0) & (r['t'] <= t1)
    c = r['cmd'][s]
    return dict(exy=float(np.linalg.norm(r['v'][s] - c[:, :2], axis=1).mean()), ewz=float(np.abs(r['wz'][s] - c[:, 2]).mean()),
                vx=float(r['v'][s, 0].mean()), vy=float(r['v'][s, 1].mean()), wz=float(r['wz'][s].mean()))


def gait(r, t0, t1):
    """Footfall statistics from the 250 Hz stance flags over (t0, t1]: duty factor per foot, stride frequency (FL
    touchdowns), phase of each foot's touchdown relative to FL in [0, 1), gait label, slip, clearance, peak force."""
    if 'h_t' not in r:
        return None
    t = r['h_t']; s = (t > t0) & (t <= t1)
    if r['fell_t'] is not None and r['fell_t'] <= t1 or s.sum() < 50:
        return None
    st = r['h_f'][s] > F_CONTACT; tt = t[s]; fp = r['h_fp'][s]
    td = [tt[1:][(~st[:-1, j]) & st[1:, j]] for j in range(4)]
    out = dict(duty=st.mean(0).tolist(), n_td=[len(x) for x in td])
    if len(td[0]) >= 3:
        P = np.diff(td[0]).mean(); out['stride_hz'] = float(1 / P)
        ph = []
        for j in range(4):
            vals = [((x - td[0][td[0] <= x].max()) / P) % 1.0 for x in td[j] if (td[0] <= x).any()]
            ph.append(float(np.angle(np.mean(np.exp(2j * np.pi * np.array(vals)))) / (2 * np.pi) % 1.0) if vals else None)
        out['phase'] = ph
        out['gait'] = label(ph)
    else:
        out['stride_hz'] = 0.0; out['phase'] = None; out['gait'] = 'no stepping' if st.all(0).any() or st.mean() > 0.95 else 'irregular'
    v = np.gradient(fp[:, :, :2], tt, axis=0); sp = np.linalg.norm(v, axis=2)
    out['slip'] = float(sp[st].mean()) if st.any() else None
    sw = ~st
    out['clear'] = [float(fp[sw[:, j], j, 2].max() - policy_np_footr()) if sw[:, j].any() else 0.0 for j in range(4)]
    out['fpeak'] = r['h_f'][s].max(0).tolist()
    return out


def policy_np_footr():
    return 0.022


def label(ph):
    """Nearest of the four symmetric gaits by the largest circular distance of the (FR, RL, RR) touchdown phases relative
    to FL: within 0.15 cycles the gait name, within 0.3 "<name> (asymmetric)", otherwise "irregular"."""
    if any(p is None for p in ph):
        return 'irregular'
    ref = dict(trot=(0.5, 0.5, 0.0), pace=(0.5, 0.0, 0.5), bound=(0.0, 0.5, 0.5), pronk=(0.0, 0.0, 0.0))
    dist = {g: max(min(abs(p - q), 1 - abs(p - q)) for p, q in zip(ph[1:], r)) for g, r in ref.items()}
    g = min(dist, key=dist.get)
    return g if dist[g] < 0.15 else (f'{g} (asymmetric)' if dist[g] < 0.3 else 'irregular')


def chatter(r):
    """Fraction of action power (mean removed) above 10 Hz, mean over joints."""
    A = r['act'] - r['act'].mean(0)
    if len(A) < 50:
        return None
    P = np.abs(np.fft.rfft(A, axis=0)) ** 2; f = np.fft.rfftfreq(len(A), 0.02)
    return float((P[f > 10].sum(0) / np.maximum(P.sum(0), 1e-12)).mean())


def standstill(r):
    """Policy steps with |cmd_xy| >= 0.2 where speed < 20 % of command while upright, as a fraction of such steps."""
    c = np.linalg.norm(r['cmd'][:, :2], axis=1); s = c >= 0.2
    if not s.any():
        return None
    return float((np.linalg.norm(r['v'][s], axis=1) < 0.2 * c[s]).mean())


def summarise(r, segs=None):
    out = dict(fell_t=r['fell_t'], T=r['T'], chatter=chatter(r), standstill=standstill(r),
               sat=float((np.abs(r['act']) > 0.99).mean()), act_abs=float(np.abs(r['act']).mean()), std=float(r['std'].mean()),
               power=float(np.abs(r['tau'] * r['dq']).sum(1).mean()), other=sorted({b for o in r['other'] for b in o}),
               other_frac=float(np.mean([len(o) > 0 for o in r['other']])))
    if segs is not None:
        t0 = 0.0; out['segments'] = []
        for dur, c in segs:
            e = track_err(r, t0 + 1.0, t0 + dur); g = gait(r, t0 + 1.0, t0 + dur)
            out['segments'].append(dict(cmd=list(c), t=(t0, t0 + dur), track=e, gait=g)); t0 += dur
    return out


def foot_ids(m):
    return [m.geom(n).id for n in ('FL', 'FR', 'RL', 'RR')]


def run(npz, outdir, tests=('B1', 'B2', 'B3', 'B4', 'B5')):
    """Runs the given tests; results of tests not run are kept from an existing summary.json."""
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True); old = outdir / 'summary.json'
    pi = Policy(npz); m = go2_model.model('repo')
    res = (json.loads(old.read_text()) if old.exists() else {}) | dict(npz=str(npz), step=int(np.load(npz)['step']))
    if 'B1' in tests:
        f, T = sched_fn(COURSE); r = rollout(m, pi, f, T, hi=True)
        res['B1'] = summarise(r, COURSE)
        np.savez_compressed(outdir / 'B1.npz', **{k: v for k, v in r.items() if isinstance(v, np.ndarray)},
                            fell_t=np.nan if r['fell_t'] is None else r['fell_t'])
    if 'B2' in tests:
        res['B2'] = []
        for J in PUSHES:
            for s in (1, -1):
                f, _ = sched_fn([(6.0, (0.5, 0, 0))]); r = rollout(m, pi, f, 6.0, push=(2.0, J, s))
                res['B2'].append(dict(J=J * s, fell_t=r['fell_t'], other=sorted({b for o in r['other'] for b in o})))
    if 'B3' in tests:
        res['B3'] = []
        for c in GRID:
            f, _ = sched_fn([(6.0, c)]); r = rollout(m, pi, f, 6.0)
            res['B3'].append(dict(cmd=[float(x) for x in c], fell_t=r['fell_t'], track=track_err(r, 2.0, 6.0)))
    if 'B4' in tests:
        res['B4'] = []
        for kind, lvl in TERRAINS:
            for seed in range(5):
                mt, ground = TR.model(kind, lvl, seed); f, _ = sched_fn([(1.0, (0, 0, 0)), (9.0, (0.5, 0, 0))])
                r = rollout(mt, pi, f, 10.0, ground=ground)
                res['B4'].append(dict(kind=kind, level=lvl, seed=seed, fell_t=r['fell_t'], x=float(r['pos'][-1, 0]),
                                      other=sorted({b for o in r['other'] for b in o})))
        res['B4_terrain_version'] = TR.TERRAIN_VERSION
    if 'B5' in tests:
        res['B5'] = []
        for mu in FRICTIONS:
            # The feet carry priority 1 in go2.xml, so the contact uses the foot's friction and the floor's is ignored
            # (MuJoCo contact-parameter mixing). Setting the floor (the first version of B5) changed nothing; found on
            # 15 Dec by the failures-page check and confirmed by test (smoke_battery S6).
            mf = go2_model.model('repo'); mf.geom_friction[foot_ids(mf), 0] = mu
            f, T = sched_fn(COURSE); r = rollout(mf, pi, f, T)
            s = summarise(r, COURSE)
            res['B5'].append(dict(mu=mu, fell_t=r['fell_t'], segments=[x['track'] for x in s['segments']]))
        res['B5_friction_set_on'] = 'feet'
    (outdir / 'summary.json').write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == '__main__':
    t = sys.argv[3].split(',') if len(sys.argv) > 3 else ('B1', 'B2', 'B3', 'B4', 'B5')
    run(sys.argv[1], sys.argv[2], t)
