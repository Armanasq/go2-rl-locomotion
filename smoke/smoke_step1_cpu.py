"""Step 1 physics smoke, CPU MuJoCo with the repository's own scene.xml and settings (the evaluation simulator).

Pass criteria, written before the first run (2026-12-15; file created before machine 05:15Z, first run shortly after):
  S1a  total mass from the MJCF equals the hand sum of the 13 <inertial> masses in go2.xml to 1e-9 kg
       (6.921 + 4 x (0.678 + 1.152 + 0.241352) = 15.206408 kg), and lies within 15 +- 1 kg (Unitree's Go2 spec: about 15 kg
       with battery; independent source).
  S1b  joint PD (no policy) on the 'home' keyframe targets, started at the keyframe with zero velocity, keeps the base height
       within 1 cm of the keyframe value 0.27 m for all t in [0, 5] s, for the gains this module trains with. The robot must
       also stay upright (tilt < 5 deg) and not drift (|xy| < 2 cm).
  S1c  the foot sphere centres at the end sit within [0, 22] mm above the floor (soft contact, MODULE_SPEC: about 9 mm).
usage: .venv-eval/bin/python smoke/smoke_step1_cpu.py   (writes smoke/step1_cpu.json, figures, media)"""
import json, os, pathlib, sys
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import mujoco
HERE = pathlib.Path(__file__).resolve().parent
MOD = HERE.parent
sys.path.insert(0, str(MOD)); from paths import MODULES  # noqa: E402
sys.path.insert(0, str(MODULES))
from common import require_model  # noqa: E402

GAINS = {'playground_go1 (Kp 35, Kd 0.5)': (35.0, 0.5), 'unitree_rl_gym_go2 (Kp 20, Kd 0.5)': (20.0, 0.5)}
HAND_MASS = 6.921 + 4 * (0.678 + 1.152 + 0.241352)


def hold(kp, kd, dur=5.0, ctrl_every=1):
    m = mujoco.MjModel.from_xml_path(require_model(scene=True)); d = mujoco.MjData(m)
    k = m.key('home').id
    mujoco.mj_resetDataKeyframe(m, d, k)
    q0 = m.key_qpos[k][7:].copy(); z0 = float(m.key_qpos[k][2])
    lo, hi = m.actuator_ctrlrange.T
    T, Z, TILT, XY, TAU = [], [], [], [], []
    n = round(dur / m.opt.timestep)
    for i in range(n):
        if i % ctrl_every == 0:
            tau = kp * (q0 - d.qpos[7:]) - kd * d.qvel[6:]
            d.ctrl[:] = np.clip(tau, lo, hi)
        mujoco.mj_step(m, d)
        R = d.xmat[1].reshape(3, 3)
        T.append(d.time); Z.append(d.qpos[2]); TILT.append(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        XY.append(np.linalg.norm(d.qpos[:2])); TAU.append(np.abs(d.ctrl).max())
    feet = [m.geom(n_).id for n_ in ('FL', 'FR', 'RL', 'RR')]
    foot_z = d.geom_xpos[feet, 2]
    Z = np.array(Z)
    return dict(kp=kp, kd=kd, z0=z0, t=np.array(T), z=Z, dz_max=float(np.abs(Z - z0).max()), z_end=float(Z[-1]),
                tilt_max=float(max(TILT)), xy_max=float(max(XY)), tau_max=float(max(TAU)), foot_z_end_mm=(foot_z * 1e3).tolist())


def main():
    m = mujoco.MjModel.from_xml_path(require_model(scene=True))
    mass = float(m.body_mass.sum())
    rows = [(m.body(i).name, float(m.body_mass[i])) for i in range(1, m.nbody)]
    res = dict(mass_mjcf=mass, mass_hand=HAND_MASS, mass_rows=rows,
               S1a=bool(abs(mass - HAND_MASS) < 1e-9 and abs(mass - 15.0) <= 1.0),
               opt=dict(timestep=m.opt.timestep, integrator=int(m.opt.integrator), cone=int(m.opt.cone),
                        impratio=m.opt.impratio, iterations=m.opt.iterations, ls_iterations=m.opt.ls_iterations,
                        solver=int(m.opt.solver)), mujoco=mujoco.__version__)
    traces = {}
    for name, (kp, kd) in GAINS.items():
        for every in (1, 2):
            h = hold(kp, kd, ctrl_every=every)
            key = f'{name}, PD every {every * 2} ms'
            traces[key] = h
            ok = h['dz_max'] <= 0.01 and h['tilt_max'] < 5 and h['xy_max'] < 0.02
            okf = all(0 <= f <= 22 for f in h['foot_z_end_mm'])
            res[key] = {k: v for k, v in h.items() if k not in ('t', 'z')} | dict(S1b=bool(ok), S1c=bool(okf))
            print(f'{key}: |z - 0.27| max {h["dz_max"]*1e3:.2f} mm, z_end {h["z_end"]:.4f}, tilt {h["tilt_max"]:.3f} deg, '
                  f'xy {h["xy_max"]*1e3:.2f} mm, |tau|max {h["tau_max"]:.2f}, feet {np.round(h["foot_z_end_mm"], 2)} mm '
                  f'-> S1b {"PASS" if ok else "FAIL"}, S1c {"PASS" if okf else "FAIL"}')
    print(f'mass {mass:.6f} kg, hand {HAND_MASS:.6f} -> S1a {"PASS" if res["S1a"] else "FAIL"}')
    (HERE / 'step1_cpu.json').write_text(json.dumps(res, indent=1))
    np.savez(HERE / 'step1_cpu_traces.npz', **{k.replace(' ', '_').replace(',', ''): np.c_[v['t'], v['z']]
                                               for k, v in traces.items()})
    # figure: standing-height trace
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import figstyle as fs
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for key, h in traces.items():
        ax.plot(h['t'], (h['z'] - h['z0']) * 1e3, label=key, lw=1.2, ls='-' if '2 ms' in key else '--')
    ax.axhspan(-10, 10, color=fs.C['good'], alpha=0.08, label='S1b band (±10 mm)')
    ax.set_xlabel('time (s)'); ax.set_ylabel('base height − 0.27 m (mm)'); ax.legend(fontsize=7); ax.set_title(
        'PD hold of the home keyframe, CPU MuJoCo, repo scene.xml')
    fs.save(fig, MOD / 'figures/step1_stand_height')
    # model render
    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, m.key('home').id); mujoco.mj_forward(m, d)
    try:
        r = mujoco.Renderer(m, 480, 640); cam = mujoco.MjvCamera(); cam.lookat[:] = (0, 0, 0.2); cam.distance = 1.1
        cam.azimuth, cam.elevation = 135, -20
        r.update_scene(d, camera=cam); import matplotlib.image as mi
        img = r.render(); import egl_guard; egl_guard.check()   # GPU1-only rule (DECISIONS D13)
        mi.imsave(MOD / 'media/step1_model_home.png', img); print('render ok')
    except Exception as e:
        print('render failed:', type(e).__name__, e)


if __name__ == '__main__':
    main()
