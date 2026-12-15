"""Step 4b checks of domain randomisation in go2_env.py, written before the runs B1-B3. Criteria fixed before the first run:
  D0  with all DR off, the edited go2_env.py equals the registered one (smoke/go2_env_at_prereg.py, sha256 ea8c31ae...):
      64 envs, same seed, 100 random-action steps: observations, privileged observations, rewards and qpos bitwise equal.
      RESULT: FAIL (max 1.8e-4), cause found by test: the registered env run twice on the GPU differs by the same amount
      (4.4e-4 m qpos), because Warp sums contact forces with atomics. D0 is therefore replaced by the compiled-program
      comparison in smoke_step4_dr_d0hlo.py (PASS after the fix it found). This script keeps the bitwise form as a record
      and reports it; D0_pass is not part of the step 4 gate.
  D1  friction known answer: 2 envs with foot friction 0.1 and 1.0, started at the keyframe with a 1.0 m/s sideways base
      velocity and action 0, slide differently; each matches CPU MuJoCo on the repo model with geom_friction set to the same
      value (same start, same PD) to <= 2 mm base position after 0.5 s.
  D2  mass known answer: with +2 kg on the base and action 0, the standing height after 2 s matches CPU MuJoCo with
      body_mass[base] += 2 to <= 1 mm (and is lower than with 0 kg).
  D3  kicks: with dr_kick = (1.5, 1, 3), over 10 s every env receives kicks at intervals within [1, 3] s and |dv| <= 1.5 m/s.
usage: XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python smoke/smoke_step4_dr.py"""
import importlib.util, json, pathlib, sys
import numpy as np
import jax, jax.numpy as jp
import mujoco
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import go2_env, go2_model  # noqa: E402
spec = importlib.util.spec_from_file_location('go2_env_prereg', HERE / 'go2_env_at_prereg.py')
E0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(E0)
res = {}

# D0
n = 64
def roll(mod):
    env = mod.Go2Joystick(num_envs=n); r = jax.jit(jax.vmap(env.reset)); st = jax.jit(jax.vmap(env.step))
    s = r(jax.random.split(jax.random.PRNGKey(3), n)); k = jax.random.PRNGKey(4); out = []
    for _ in range(100):
        k, sk = jax.random.split(k); s = st(s, jax.random.uniform(sk, (n, 12), minval=-1, maxval=1))
        out.append(np.concatenate([np.asarray(s.obs['state']).ravel(), np.asarray(s.obs['privileged_state']).ravel(),
                                   np.asarray(s.reward).ravel(), np.asarray(s.pipeline_state.qpos).ravel()]))
    return np.array(out)
a, b = roll(E0), roll(go2_env)
res['D0_max_abs_diff'] = float(np.abs(a - b).max()); res['D0_pass'] = bool(np.array_equal(a, b))
print('D0', res['D0_max_abs_diff'], flush=True)

# D1
def gpu_slide(mu):
    env = go2_env.Go2Joystick(reset_xy=0, reset_vel=0, reset_yaw=0, noise_level=0, dr_friction=(mu, mu))
    s = jax.jit(env.reset)(jax.random.PRNGKey(0)); st = jax.jit(env.step)
    s = s.replace(pipeline_state=s.pipeline_state.replace(qvel=s.pipeline_state.qvel.at[1].set(1.0)))
    for _ in range(25):
        s = st(s, jp.zeros(12))
    return np.asarray(s.pipeline_state.qpos[:3])
def cpu_run(mu=0.8, dm=0.0, vy=0.0, T=0.5):
    m = go2_model.model('repo'); m.geom_friction[[m.geom(f).id for f in go2_env.FEET], 0] = mu; m.body_mass[1] += dm
    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); d.qvel[1] = vy; mujoco.mj_forward(m, d)
    lo, hi = m.actuator_ctrlrange.T; q0 = m.key_qpos[0][7:]
    for _ in range(round(T / 0.004)):
        d.ctrl[:] = np.clip(35 * (q0 - d.qpos[7:]) - 0.5 * d.qvel[6:], lo, hi); mujoco.mj_step(m, d); mujoco.mj_step(m, d)
    return d.qpos[:3].copy()
for mu in (0.1, 1.0):
    g, c = gpu_slide(mu), cpu_run(mu=mu, vy=1.0)
    res[f'D1_mu{mu}'] = dict(gpu=g.tolist(), cpu=c.tolist(), diff_mm=float(np.abs(g - c).max() * 1e3))
res['D1_pass'] = bool(all(res[f'D1_mu{mu}']['diff_mm'] <= 2 for mu in (0.1, 1.0)) and
                      abs(res['D1_mu0.1']['gpu'][1] - res['D1_mu1.0']['gpu'][1]) > 0.005)
print('D1', {k: v for k, v in res.items() if k.startswith('D1')}, flush=True)

# D2
def gpu_mass(dm):
    env = go2_env.Go2Joystick(reset_xy=0, reset_vel=0, reset_yaw=0, noise_level=0, dr_mass=(dm, dm))
    s = jax.jit(env.reset)(jax.random.PRNGKey(0)); st = jax.jit(env.step)
    for _ in range(100):
        s = st(s, jp.zeros(12))
    return float(s.pipeline_state.qpos[2])
z2g, z0g, z2c = gpu_mass(2.0), gpu_mass(0.0), float(cpu_run(dm=2.0, T=2.0)[2])
res['D2'] = dict(z_gpu_plus2=z2g, z_gpu_0=z0g, z_cpu_plus2=z2c, diff_mm=abs(z2g - z2c) * 1e3)
res['D2_pass'] = bool(abs(z2g - z2c) * 1e3 <= 1 and z2g < z0g)
print('D2', res['D2'], flush=True)

# D3
env = go2_env.Go2Joystick(num_envs=16, dr_kick=(1.5, 1.0, 3.0))
r = jax.jit(jax.vmap(env.reset)); st = jax.jit(jax.vmap(env.step))
s = r(jax.random.split(jax.random.PRNGKey(5), 16)); last = np.zeros((16, 3)); times = [[] for _ in range(16)]; mags = []
for t in range(500):
    s = st(s, jnp_zero := jp.zeros((16, 12)))
    kv = np.asarray(s.info['kick'])
    for i in range(16):
        if not np.array_equal(kv[i], last[i]):
            times[i].append(t * 0.02); mags.append(np.linalg.norm(kv[i]))
    last = kv
gaps = np.concatenate([np.diff(t) for t in times if len(t) > 1])
res['D3'] = dict(kicks_per_env=[len(t) for t in times], gap_min=float(gaps.min()), gap_max=float(gaps.max()),
                 mag_max=float(max(mags)))
res['D3_pass'] = bool(min(len(t) for t in times) >= 3 and gaps.min() >= 1.0 - 0.021 and gaps.max() <= 3.0 + 0.041 and max(mags) <= 1.5)
print('D3', res['D3'], flush=True)
print(json.dumps({k: v for k, v in res.items() if k.endswith('pass')}))
(HERE / 'step4_dr.json').write_text(json.dumps(res, indent=1))

# D4 (added 07:22Z, before any DR training): per-env model fields inside vmap. Criterion: 4 vmapped envs with foot friction
# (0.1, 0.4, 1.0, 1.2) and added base mass (0, +2, -1, +1), the 1 m/s sideways start of D1, action 0, 0.5 s: each env's base
# position matches its own CPU MuJoCo run (same friction and mass) to <= 2 mm.
MUS4 = [0.1, 0.4, 1.0, 1.2]; DMS4 = [0.0, 2.0, -1.0, 1.0]
env = go2_env.Go2Joystick(num_envs=4, reset_xy=0, reset_vel=0, reset_yaw=0, noise_level=0, dr_friction=(0.1, 1.2),
                          dr_mass=(-1.0, 2.0))
s = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), 4))
s = s.replace(info=s.info | dict(mu=jp.asarray(MUS4, jp.float32), dm=jp.asarray(DMS4, jp.float32)),
              pipeline_state=s.pipeline_state.replace(qvel=s.pipeline_state.qvel.at[:, 1].set(1.0)))
st = jax.jit(jax.vmap(env.step))
for _ in range(25):
    s = st(s, jp.zeros((4, 12)))
G = np.asarray(s.pipeline_state.qpos[:, :3])
rows = []
for i in range(4):
    c = cpu_run(mu=MUS4[i], dm=DMS4[i], vy=1.0)
    rows.append(dict(mu=MUS4[i], dm=DMS4[i], gpu=G[i].tolist(), cpu=c.tolist(), diff_mm=float(np.abs(G[i] - c).max() * 1e3)))
res['D4'] = rows; res['D4_pass'] = bool(all(r['diff_mm'] <= 2 for r in rows))
print('D4', [(r['mu'], r['dm'], round(r['diff_mm'], 4)) for r in rows], res['D4_pass'], flush=True)
(HERE / 'step4_dr.json').write_text(json.dumps(res, indent=1))
