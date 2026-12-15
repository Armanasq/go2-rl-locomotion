"""Adapter and timing check: the same deterministic policy, the same start (home keyframe, zero velocity, yaw 0), the same
fixed command, in the MJX training env (Warp, GPU1, float32) and in a CPU MuJoCo loop that uses policy_np.observation and
the 4 ms torque hold exactly as policy_np.HarnessController does (float64).
Pass criteria, written before the first run:
  A1  the observation the CPU side builds at policy step 0 equals the env's noise-free observation to 1e-5 (all 48 entries);
  A2  over the first 0.5 s (25 policy steps), base position within 2 mm and joint angles within 0.02 rad (the step 1c
      tolerances; closed loop amplifies differences, so only a short window is a fair known answer);
  measured without threshold: the same over 2 s.
usage: XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python smoke/smoke_sim2sim_trace.py <policy.npz> [vx vy wz]"""
import json, pathlib, sys
import numpy as np
import jax, jax.numpy as jp
import mujoco
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import go2_env, go2_model, policy_np  # noqa: E402

npz = sys.argv[1]; cmd = np.array([float(x) for x in sys.argv[2:5]]) if len(sys.argv) > 4 else np.array([0.5, 0, 0])
pi = policy_np.NumpyPolicy(npz); N = 100
env = go2_env.Go2Joystick(reset_xy=0.0, reset_vel=0.0, reset_yaw=0.0, noise_level=0.0, obs_linvel=pi.linvel,
                          obs_history=pi.H)                     # the export's observation options (D17)
s = jax.jit(env.reset)(jax.random.PRNGKey(0)); step = jax.jit(env.step)
s = s.replace(info=s.info | dict(command=jp.asarray(cmd, jp.float32), steps_until_next_cmd=jp.asarray(10 ** 6, jp.int32)))
F = 48 if pi.linvel else 45                                     # one frame; the command is its last 3 numbers
s = s.replace(obs=s.obs | dict(state=s.obs['state'].at[F - 3:F].set(jp.asarray(cmd, jp.float32))))
if pi.H > 1:
    s = s.replace(info=s.info | dict(obs_hist=s.info['obs_hist'].at[0, F - 3:F].set(jp.asarray(cmd, jp.float32))))
G_obs, G_q = [np.asarray(s.obs['state'])], [np.asarray(s.pipeline_state.qpos)]
for k in range(N):
    a = pi(np.asarray(s.obs['state'], np.float64))
    s = step(s, jp.asarray(a, jp.float32)); G_obs.append(np.asarray(s.obs['state'])); G_q.append(np.asarray(s.pipeline_state.qpos))
# CPU
m = go2_model.model('repo'); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
lo, hi = m.actuator_ctrlrange.T; a = np.zeros(12); C_obs, C_q = [], [d.qpos.copy()]; pi.reset_obs()
for k in range(N):
    o = pi.obs(d, a, cmd); C_obs.append(o)
    a = pi(o); tgt = policy_np.Q_HOME + pi.scale * a
    for tick in range(5):
        d.ctrl[:] = np.clip(pi.kp * (tgt - d.qpos[7:]) - pi.kd * d.qvel[6:], lo, hi)
        mujoco.mj_step(m, d); mujoco.mj_step(m, d)
    C_q.append(d.qpos.copy())
G_q, C_q = np.array(G_q), np.array(C_q)
res = dict(A1_obs0_maxdiff=float(np.abs(G_obs[0] - C_obs[0]).max()))
for name, n in (('0.5s', 25), ('2s', 100)):
    res[f'pos_mm_{name}'] = float(np.abs(G_q[:n + 1, :3] - C_q[:n + 1, :3]).max() * 1e3)
    res[f'joint_rad_{name}'] = float(np.abs(G_q[:n + 1, 7:] - C_q[:n + 1, 7:]).max())
res['x_end_gpu'] = float(G_q[-1, 0]); res['x_end_cpu'] = float(C_q[-1, 0])
res['A1_pass'] = res['A1_obs0_maxdiff'] <= 1e-5
res['A2_pass'] = res['pos_mm_0.5s'] <= 2 and res['joint_rad_0.5s'] <= 0.02
print(json.dumps(res, indent=1))
tag = '_'.join(f'{x:g}' for x in cmd); res['cmd'] = cmd.tolist()
out = pathlib.Path(npz).parent / f'sim2sim_trace_{tag}.json'; out.write_text(json.dumps(res, indent=1))
np.savez(pathlib.Path(npz).parent / f'sim2sim_trace_{tag}.npz', gpu=G_q, cpu=C_q)
