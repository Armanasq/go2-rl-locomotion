"""Why does G1nv's MJX-vs-CPU pelvis trace (G1-P4) reach 10.7 mm when G1's is 3.4 mm? Diagnostic, criteria fixed before running:
  D1 known answer: CPU closed loop against itself from the same state differs by exactly 0.0 mm
  D2 open loop: the MJX rollout's actions replayed in CPU MuJoCo (no policy feedback); max pelvis difference over 0.5 s
  D3 sensitivity: CPU closed loop against CPU closed loop with qpos[7] (first joint) nudged by 1e-6 rad; max difference over 0.5 s
Reading, fixed before running: G1nv D2 close to G1 D2 and G1nv D3 much larger than G1 D3 means the closed loop amplifies small
differences (policy sensitivity), not a larger simulator mismatch. P4 is FAIL either way; this only names a cause.
Command (0.5, 0, 0), key 0, as evaluate_g1.py's trace. Writes humanoid/diag/diag_trace_g1nv.json.
usage: CUDA_VISIBLE_DEVICES=1 .venv-hum/bin/python humanoid/diag/diag_trace_g1nv.py"""
import json, pathlib, sys
import numpy as np
import jax, jax.numpy as jp
import mujoco
from mujoco import mjx
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import evaluate_g1 as ev  # noqa: E402

CMD = (0.5, 0.0, 0.0)


def mjx_actions(env, infer, key, n):
    step = jax.jit(env.step); s = ev.start(env, CMD, key); acts, pos = [], []
    for _ in range(n):
        a, _ = infer(s.obs, key); acts.append(np.asarray(a)); s = step(s, a)
        s = s.replace(info=dict(s.info) | dict(command=jp.asarray(CMD, jp.float32)))
        pos.append(np.asarray(s.data.qpos[:3]))
    return acts, np.array(pos)


def cpu_open(env, key, acts):
    s0 = ev.start(env, CMD, key); m, d = ev.cpu_start(env, s0); pos = []
    default = np.asarray(env._default_pose); scale = env._config.action_scale
    for a in acts:
        d.ctrl[:] = default + a * scale
        for _ in range(env.n_substeps):
            mujoco.mj_step(m, d)
        pos.append(d.qpos[:3].copy())
    return np.array(pos)


def cpu_closed(env, infer, key, n, nudge=0.0):
    s0 = ev.start(env, CMD, key); m, d = ev.cpu_start(env, s0)
    if nudge:
        d.qpos[7] += nudge; mujoco.mj_forward(m, d)
    info = dict(s0.info); obs_fn = jax.jit(lambda dd, inf: env._get_obs(dd, inf, jp.zeros(2, bool)))
    obs = obs_fn(mjx.put_data(m, d), info) if nudge else s0.obs
    default = np.asarray(env._default_pose); scale = env._config.action_scale; pos = []
    for _ in range(n):
        a, _ = infer(obs, key); a = np.asarray(a); d.ctrl[:] = default + a * scale
        for _ in range(env.n_substeps):
            mujoco.mj_step(m, d)
        info['last_last_act'] = info['last_act']; info['last_act'] = jp.asarray(a)
        ph = info['phase'] + info['phase_dt']; info['phase'] = jp.fmod(ph + jp.pi, 2 * jp.pi) - jp.pi
        obs = obs_fn(mjx.put_data(m, d), info); pos.append(d.qpos[:3].copy())
    return np.array(pos)


def mm(a, b):
    return float(np.max(np.abs(a - b)) * 1e3)


def run(pkl):
    env, infer, _ = ev.load(pkl); key = jax.random.PRNGKey(0); n = int(0.5 / env.dt)
    acts, pm = mjx_actions(env, infer, key, n)
    pc = cpu_closed(env, infer, key, n)
    r = dict(n_steps=n, P4_trace_mm=mm(pm, pc),
             D1_cpu_vs_cpu_mm=mm(pc, cpu_closed(env, infer, key, n)),
             D2_open_loop_mm=mm(pm, cpu_open(env, key, acts)),
             D3_nudge_1em6_mm=mm(pc, cpu_closed(env, infer, key, n, nudge=1e-6)))
    print(pkl, r, flush=True)
    return r


if __name__ == '__main__':
    out = {k: run(f'humanoid/runs/{k}/final.pkl') for k in ('G1', 'G1nv')}
    out['D1_pass'] = all(out[k]['D1_cpu_vs_cpu_mm'] == 0.0 for k in ('G1', 'G1nv'))
    (HERE / 'diag_trace_g1nv.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
