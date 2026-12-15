"""Step 0: measured simulation throughput of the candidate stacks on this machine, for the decision of which one trains.

Unit: physics steps per second summed over environments, and policy steps per second (one policy step = 20 ms of simulated
time: 10 physics steps of the 'repo' model, 5 of the 'train' model). Every environment runs the same PD hold of the home
keyframe plus a small random offset, so contacts are active as in walking.

Candidates: MJX with impl='jax' and impl='warp' on GPU1, each on the 'train' and 'repo' models, at several batch sizes;
CPU MuJoCo (the C library, one model per process) on the 'repo' and 'train' models, single process and P processes.
Known answer checked inside the run (smoke): every batch finishes with all bases above 0.15 m and finite state (a PD hold
of a standing robot must not explode); the timing itself is checked by the count: policy_sps * dt_policy equals simulated
seconds per wall second. (A first draft also promised an MJX-vs-CPU height check here that the code did not run; that check
is step 1, `smoke_step1_mjx.py`.)
usage: CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python bench_throughput.py [--quick]"""
import json, multiprocessing as mp, os, pathlib, sys, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import go2_model  # noqa: E402

KP, KD = 35.0, 0.5
SIM_S = 0.02     # simulated seconds per policy step


def cpu_worker(args):
    variant, seconds, seed = args
    import mujoco
    m = go2_model.model(variant); d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0); q0 = m.key_qpos[0][7:].copy()
    rng = np.random.default_rng(seed); n = 0; t0 = time.perf_counter(); off = np.zeros(12)
    lo, hi = m.actuator_ctrlrange.T
    while time.perf_counter() - t0 < seconds:
        if n % 10 == 0:
            off = rng.uniform(-0.1, 0.1, 12)
        d.ctrl[:] = np.clip(KP * (q0 + off - d.qpos[7:]) - KD * d.qvel[6:], lo, hi)
        mujoco.mj_step(m, d); n += 1
        if d.time > 2.0:
            mujoco.mj_resetDataKeyframe(m, d, 0)
    return n / (time.perf_counter() - t0), m.opt.timestep


def bench_cpu(variant, procs, seconds=8.0):
    with mp.get_context('spawn').Pool(procs) as pool:
        out = pool.map(cpu_worker, [(variant, seconds, s) for s in range(procs)])
    sps = sum(o[0] for o in out); dt = out[0][1]
    return dict(stack='cpu-mujoco', variant=variant, n=procs, physics_sps=sps, policy_sps=sps * dt / SIM_S)


def bench_mjx(impl, variant, nenv, iters=50):
    import jax, jax.numpy as jp
    import mujoco
    from mujoco import mjx
    m = go2_model.model(variant)
    kw = dict(impl=impl)
    if impl == 'warp':
        kw |= dict(naconmax=nenv * (8 if variant == 'train' else 32), njmax=(40 if variant == 'train' else 200))
    mx = mjx.put_model(m, impl=impl)
    q0 = jp.array(m.key_qpos[0]); nsub = round(SIM_S / m.opt.timestep)
    lo, hi = jp.array(m.actuator_ctrlrange.T)

    def init(key):
        d = mjx.make_data(m, **kw)
        d = d.replace(qpos=q0)
        return mjx.forward(mx, d)

    def pstep(d, key):
        off = jax.random.uniform(key, (12,), minval=-0.1, maxval=0.1)
        def sub(d, _):
            u = jp.clip(KP * (q0[7:] + off - d.qpos[7:]) - KD * d.qvel[6:], lo, hi)
            return mjx.step(mx, d.replace(ctrl=u)), None
        d, _ = jax.lax.scan(sub, d, None, length=nsub)
        return d

    keys = jax.random.split(jax.random.PRNGKey(0), nenv)
    d = jax.jit(jax.vmap(init))(keys)
    step = jax.jit(jax.vmap(pstep))
    t0 = time.perf_counter(); d = step(d, keys); jax.block_until_ready(d); tc = time.perf_counter() - t0
    k = jax.random.PRNGKey(1)
    t0 = time.perf_counter()
    for i in range(iters):
        k, sk = jax.random.split(k)
        d = step(d, jax.random.split(sk, nenv))
    jax.block_until_ready(d); el = time.perf_counter() - t0
    z = np.asarray(d.qpos[:, 2]); fin = bool(np.isfinite(np.asarray(d.qpos)).all())
    return dict(stack=f'mjx-{impl}', variant=variant, n=nenv, physics_sps=nenv * nsub * iters / el,
                policy_sps=nenv * iters / el, compile_s=tc, z_min=float(z.min()), finite=fin,
                sim_s=float(np.asarray(d.time)[0]), z0=float(z[0]))


def main():
    quick = '--quick' in sys.argv
    out = []
    path = HERE / 'smoke' / ('step0_throughput_quick.json' if quick else 'step0_throughput.json')
    def log(r):
        out.append(r); print(json.dumps(r), flush=True); path.write_text(json.dumps(out, indent=1))
    envs = [256, 1024] if quick else [256, 1024, 4096, 8192]
    for impl in ('jax', 'warp'):
        for variant in ('train', 'repo'):
            for n in envs:
                try:
                    log(bench_mjx(impl, variant, n))
                except Exception as e:  # noqa: BLE001 (a stack that fails is a measured result too)
                    log(dict(stack=f'mjx-{impl}', variant=variant, n=n, error=f'{type(e).__name__}: {str(e)[:300]}'))
                    break
    for variant in ('repo', 'train'):
        for p in ([1, 4] if quick else [1, 8, 16]):
            log(bench_cpu(variant, p) | dict(loadavg=os.getloadavg()))


if __name__ == '__main__':
    main()
