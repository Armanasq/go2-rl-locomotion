"""Step 1c: MJX against CPU MuJoCo on the same 1 s rollout.

Rollout: start at the 'home' keyframe, 50 policy steps of 20 ms; each holds a joint target q_home + a_k, a_k drawn once from
U(-0.15, 0.15) rad per joint with seed 0 (the same list for every simulator); torque = Kp (target - q) - Kd dq, Kp 35,
Kd 0.5, clipped, recomputed every physics step from that simulator's own state (closed loop, as in training).

Pass criteria, written before the first run (2026-12-15, file written at machine 05:23:53Z):
  C1  same model ('train'), MJX impl=warp (float32, GPU1) against CPU MuJoCo (float64): over the 1 s, max |base position
      difference| <= 2 mm and max |joint angle difference| <= 0.02 rad. The tolerance is set by float32 contact solving
      over 250 steps; it is not a bound I derived.
  C2  the same for MJX impl=jax on 'train'.
  C3  same model ('repo'), MJX impl=warp against CPU MuJoCo: the same tolerances.
  Measured, no threshold (the model gap that the sim-to-sim check later scores in closed loop): CPU 'train' against CPU
  'repo', and CPU 'train' at iterations 4 against iterations 50 (the Warp warning "solver iterations limit reached" in step 0).
usage: CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python smoke/smoke_step1_mjx.py"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import go2_model  # noqa: E402

KP, KD, N_POL, T_POL = 35.0, 0.5, 50, 0.02
A = np.random.default_rng(0).uniform(-0.15, 0.15, (N_POL, 12))


def cpu(variant, **over):
    import mujoco
    m = go2_model.model(variant, **over); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
    q0 = m.key_qpos[0][7:]; lo, hi = m.actuator_ctrlrange.T; nsub = round(T_POL / m.opt.timestep)
    P, Q = [d.qpos[:3].copy()], [d.qpos[7:].copy()]
    for k in range(N_POL):
        for _ in range(nsub):
            d.ctrl[:] = np.clip(KP * (q0 + A[k] - d.qpos[7:]) - KD * d.qvel[6:], lo, hi); mujoco.mj_step(m, d)
        P.append(d.qpos[:3].copy()); Q.append(d.qpos[7:].copy())
    return np.array(P), np.array(Q)


def mjx_run(variant, impl, **over):
    import jax, jax.numpy as jp
    from mujoco import mjx
    m = go2_model.model(variant, **over)
    kw = dict(impl=impl) | (dict(naconmax=64, njmax=200) if impl == 'warp' else {})
    mx = mjx.put_model(m, impl=impl)
    d = mjx.make_data(m, **kw).replace(qpos=jp.array(m.key_qpos[0]))
    d = mjx.forward(mx, d)
    q0 = jp.array(m.key_qpos[0][7:]); lo, hi = jp.array(m.actuator_ctrlrange.T); nsub = round(T_POL / m.opt.timestep)

    @jax.jit
    def pstep(d, a):
        def sub(d, _):
            return mjx.step(mx, d.replace(ctrl=jp.clip(KP * (q0 + a - d.qpos[7:]) - KD * d.qvel[6:], lo, hi))), None
        return jax.lax.scan(sub, d, None, length=nsub)[0]
    P, Q = [np.asarray(d.qpos[:3])], [np.asarray(d.qpos[7:])]
    for k in range(N_POL):
        d = pstep(d, jp.array(A[k], dtype=jp.float32))
        P.append(np.asarray(d.qpos[:3])); Q.append(np.asarray(d.qpos[7:]))
    return np.array(P), np.array(Q)


def diff(a, b):
    return dict(pos_mm=float(np.abs(a[0] - b[0]).max() * 1e3), joint_rad=float(np.abs(a[1] - b[1]).max()),
                z_end_mm=float((a[0][-1, 2] - b[0][-1, 2]) * 1e3))


def main():
    R = {}; T = {}
    T['cpu_train'] = cpu('train'); T['cpu_repo'] = cpu('repo'); T['cpu_train_it50'] = cpu('train', iterations=50, ls_iterations=50)
    for impl, var in (('warp', 'train'), ('jax', 'train'), ('warp', 'repo')):
        try:
            T[f'mjx_{impl}_{var}'] = mjx_run(var, impl)
        except Exception as e:  # noqa: BLE001
            R[f'mjx_{impl}_{var}_error'] = f'{type(e).__name__}: {str(e)[:300]}'
    # C1b, added after C1 FAILED (2.65 mm against 2 mm), prediction written before its run: the failure is the unconverged
    # 4-iteration solver, so Warp and CPU on 'train' with iterations 50 / ls 50 agree within the C1 tolerances.
    try:
        T['mjx_warp_train_it50'] = mjx_run('train', 'warp', iterations=50, ls_iterations=50)
    except Exception as e:  # noqa: BLE001
        R['mjx_warp_train_it50_error'] = str(e)[:300]
    tol = lambda r: r['pos_mm'] <= 2 and r['joint_rad'] <= 0.02  # noqa: E731
    for c, (a, b) in dict(C1=('mjx_warp_train', 'cpu_train'), C2=('mjx_jax_train', 'cpu_train'),
                          C3=('mjx_warp_repo', 'cpu_repo'), C1b=('mjx_warp_train_it50', 'cpu_train_it50')).items():
        if a in T:
            r = diff(T[a], T[b]); R[c] = r | dict(pass_=bool(tol(r)))
    R['gap_train_vs_repo_cpu'] = diff(T['cpu_train'], T['cpu_repo'])
    R['gap_iter4_vs_iter50_cpu'] = diff(T['cpu_train'], T['cpu_train_it50'])
    print(json.dumps(R, indent=1))
    (HERE / 'step1_mjx.json').write_text(json.dumps(R, indent=1))
    np.savez(HERE / 'step1_mjx_traces.npz', **{k: np.c_[v[0], v[1]] for k, v in T.items()})
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from paths import MODULES; sys.path.insert(0, str(MODULES)); import figstyle as fs
    t = np.arange(N_POL + 1) * T_POL
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    sty = dict(cpu_train=dict(color=fs.C['gt'], lw=3, alpha=0.6), mjx_warp_train=dict(color=fs.C['est'], ls='--'),
               mjx_jax_train=dict(color=fs.C['est2'], ls=':'), cpu_repo=dict(color=fs.C['plan'], lw=2),
               mjx_warp_repo=dict(color=fs.C['plan'], ls='--', lw=1), cpu_train_it50=dict(color='k', ls='-.', lw=0.8))
    for k, v in T.items():
        ax[0].plot(t, v[0][:, 2] * 1e3, label=k, **sty.get(k, {}))
        ax[1].plot(t, v[1][:, 2], label=k, **sty.get(k, {}))
    ax[0].set_ylabel('base height (mm)'); ax[1].set_ylabel('FL knee angle (rad)')
    for a in ax:
        a.set_xlabel('time (s)')
    ax[1].legend(fontsize=7); fig.suptitle('Same 1 s PD rollout (seeded targets) in each simulator')
    fs.save(fig, HERE.parent / 'figures/step1_mjx_vs_cpu')


if __name__ == '__main__':
    main()
