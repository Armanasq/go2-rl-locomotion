"""Smoke test of the learning-dynamics battery (PREREG addendum 5): real code, real final checkpoint of run C, small amount.
Pass criteria, written before the first run:
  S1 standing load: over 1-2 s of the course (stand command), mean sum of foot normal forces / g equals the total mass
     from an independent reader (ElementTree over the MJCF files, sum of <inertial mass>) within 2 %
  S2 velocity: (a) MuJoCo's semi-implicit Euler identity qpos[0:3]_{k+1} - qpos[0:3]_k = h qvel[0:3]_{k+1} holds to
     1e-12 m over 500 physics steps of the same policy, confirming qvel[0:3] is the world-frame linear velocity the
     battery rotates into the body frame; (b) over the vx 0.5 segment (3-6 s), the mean of the logged world-frame x
     velocity equals displacement / time within 0.01 m/s (50 Hz samples of a gait-periodic speed). Refined before the
     first run from the registered "1e-3 m/s": 50 Hz sampling cannot meet 1e-3 on a periodic velocity; (a) carries it
  S3 terrain: a sphere of radius r placed 0.2 r into the generated surface at 300 random grid nodes per terrain reports a
     contact with the height field at penetration 0.2 r / sqrt(1 + |grad H|^2); the max error over nodes, measured at
     r = 10, 3 and 1 mm and fitted linearly in r, has an intercept (zero-size probe) within 0.1 mm. ground() equals the
     grid at the nodes (included in the error)
     History, reported in full:
     - Registered check: mj_ray at grid nodes within 1 mm. FAIL: 1 of 1200 exact-node rays returned 0.0 for 0.09 (step),
       and rays 1e-9 m off nodes missed along whole columns (slope 15, x = 1.88 m, 0.0 for 0.37). Rays 1e-12 m away and
       1600 other exact-node rays hit. Cause found by test: mj_ray has numerical gaps at cell boundaries. Physics uses
       collision, not rays, so the check moved to the collision geometry; ray misses are still counted (S3_ray_misses)
     - Second check: 1 cm probe within 0.5 mm. Slopes and step passed; 4 cm rough failed at 3.2 mm. A radius scan showed
       error = 1.974 x penetration at r = 10, 3 and 1 mm, proportional to probe size (a curvature effect of a finite
       sphere on a bumpy surface), which a wrong height field (a size-independent offset) cannot produce. Hence the
       zero-size criterion above
  S4 no NaN in any logged array, and no Python warnings
  S5 end to end: the course summary has 8 segments, each with tracking numbers or a fall time
  S6 B5 friction reaches the contact. Known answer, MuJoCo contact-parameter mixing: with unequal priority the
     higher-priority geom's friction is used, and the Go2 feet have priority 1. Pass: after B5's edit, every foot contact
     in a 0.4 s standing rollout reports friction mu exactly. Added 15 Dec after the first B5 edited the floor and was a
     no-op (the failures-page check found it; contacts read 0.8 at every mu)
usage: .venv-eval/bin/python dynamics/smoke_battery.py [npz=runs/C/final.npz]"""
import json, pathlib, sys, warnings, xml.etree.ElementTree as ET
warnings.simplefilter('error')
import numpy as np
import mujoco
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import battery as B, terrain as TR, go2_model, policy_np  # noqa: E402
from paths import MODULES  # noqa: E402

npz = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / 'runs/C/final.npz')
res = {}

# S1
xml = MODULES / 'assets/unitree_go2/go2.xml'
mass_xml = sum(float(e.get('mass')) for e in ET.parse(xml).iter('inertial'))
m = go2_model.model('repo'); pi = B.Policy(npz)
f, T = B.sched_fn(B.COURSE); r = B.rollout(m, pi, f, 8.0, hi=True)
s = (r['h_t'] > 1.0) & (r['h_t'] <= 2.0)
load = r['h_f'][s].sum(1).mean() / 9.81
res['S1'] = dict(mass_xml=mass_xml, mass_mj=float(mujoco.mj_getTotalmass(m)), load_kg=float(load),
                 pass_=abs(load - mass_xml) / mass_xml < 0.02)

# S2a
d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d); a = np.zeros(12); err = 0.0; pi.reset_obs()
for k in range(500):
    if k % 10 == 0:
        a, _ = pi.full(pi.obs(d, a, np.array([0.5, 0, 0]))); tgt = policy_np.Q_HOME + pi.scale * a
    if k % 2 == 0:
        d.ctrl[:] = np.clip(pi.kp * (tgt - d.qpos[7:]) - pi.kd * d.qvel[6:], *m.actuator_ctrlrange.T)
    p0 = d.qpos[:3].copy(); mujoco.mj_step(m, d)
    err = max(err, float(np.abs(d.qpos[:3] - p0 - m.opt.timestep * d.qvel[:3]).max()))
# S2b
seg = (r['t'] > 3.0) & (r['t'] <= 6.0); idx = np.where(seg)[0]
vw = []
for k in idx:
    R = policy_np.quat_R(r['h_qpos'][5 * (k + 1) - 1][3:7]); vw.append((R @ np.r_[r['v'][k], 0])[0])
disp = (r['pos'][idx[-1], 0] - r['pos'][idx[0] - 1, 0]) / (r['t'][idx[-1]] - r['t'][idx[0] - 1])
res['S2'] = dict(euler_identity_max_m=err, mean_vx_world=float(np.mean(vw)), disp_rate=float(disp),
                 pass_=err < 1e-12 and abs(np.mean(vw) - disp) < 0.01)

# S3: contact probe on the collision geometry the feet use, in the zero-size limit; mj_ray misses recorded separately
worst = {}; misses = 0; fits = {}
for kind, lvl in (('rough', 0.04), ('slope', 15), ('slope', -10), ('step', 0.09)):
    xs, ys, H = TR.height(kind, lvl, 2); E = []
    for rad in (0.01, 0.003, 0.001):
        mt, ground = TR.model(kind, lvl, 2, probe=True); mt.geom_size[mt.geom('probe').id, 0] = rad
        dd = mujoco.MjData(mt); dd.qpos[2] = 50.0; tid = mt.geom('terrain').id; pid = mt.geom('probe').id
        pq = mt.jnt_qposadr[mt.joint('probe').id]; dd.qpos[pq + 3] = 1.0; gid = np.zeros(1, np.int32); e = 0.0
        rng = np.random.default_rng(0); pen = 0.2 * rad
        for n in range(300):
            i, j = rng.integers(5, len(xs) - 5), rng.integers(5, len(ys) - 5)
            if kind == 'step' and abs(i - np.argmax(H[j] > 0)) <= 1:
                continue                   # at the edge the nearest surface is the riser, not the tread below the probe
            gx = (H[j, i + 1] - H[j, i - 1]) / (2 * TR.DX); gy = (H[j + 1, i] - H[j - 1, i]) / (2 * TR.DX)
            dd.qpos[pq:pq + 3] = [xs[i], ys[j], H[j, i] + rad - pen]; mujoco.mj_forward(mt, dd)
            ds = [dd.contact[c].dist for c in range(dd.ncon) if {dd.contact[c].geom1, dd.contact[c].geom2} == {tid, pid}]
            e = max(e, abs(min(ds) + pen / np.sqrt(1 + gx * gx + gy * gy)) if ds else 1.0, abs(ground(xs[i], ys[j]) - H[j, i]))
            if rad == 0.01:
                dist = mujoco.mj_ray(mt, dd, np.array([xs[i], ys[j], 5.0]), np.array([0, 0, -1.0]), None, 1, -1, gid)
                misses += gid[0] == tid and abs((5.0 - dist) - H[j, i]) > 1e-3
        E.append(e)
    slope_, icpt = np.polyfit([0.01, 0.003, 0.001], E, 1)
    worst[f'{kind}{lvl}'] = E; fits[f'{kind}{lvl}'] = float(icpt)
res['S3'] = dict(max_err_m_at_r_10_3_1mm=worst, zero_size_intercept_m=fits, pass_=max(abs(v) for v in fits.values()) < 1e-4)
res['S3_ray_misses'] = int(misses)

# S4, S5
import tempfile, os
SMOKE_DIR = os.path.join(tempfile.gettempdir(), 'smoke_battery')
full = B.run(npz, SMOKE_DIR, ('B1',))
z = np.load(os.path.join(SMOKE_DIR, 'B1.npz'))
nan = [k for k in z.files if z[k].dtype.kind == 'f' and np.isnan(z[k]).any() and k != 'fell_t']
segs = full['B1']['segments']
res['S4'] = dict(nan_arrays=nan, pass_=not nan)
res['S5'] = dict(n_segments=len(segs), fell_t=full['B1']['fell_t'],
                 seg=[(x['cmd'], None if x['track'] is None else round(x['track']['exy'], 4),
                       None if x['gait'] is None else x['gait'].get('gait')) for x in segs],
                 pass_=len(segs) == 8 and all(x['track'] is not None or full['B1']['fell_t'] for x in segs))
fr = {}
for mu in B.FRICTIONS:
    mf = go2_model.model('repo'); mf.geom_friction[B.foot_ids(mf), 0] = mu; df = mujoco.MjData(mf)
    mujoco.mj_resetDataKeyframe(mf, df, 0)
    for _ in range(200):
        mujoco.mj_step(mf, df)
    ft = set(B.foot_ids(mf))
    fr[str(mu)] = sorted({float(df.contact[i].friction[0]) for i in range(df.ncon) if {df.contact[i].geom1, df.contact[i].geom2} & ft})
res['S6'] = dict(contact_mu=fr, pass_=all(v and all(abs(x - float(k)) < 1e-9 for x in v) for k, v in fr.items()))
res['all_pass'] = all(v['pass_'] for v in res.values() if isinstance(v, dict))
print(json.dumps(res, indent=1, default=float))
(HERE / 'smoke_battery.json').write_text(json.dumps(res, indent=1, default=float))
