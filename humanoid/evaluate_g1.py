"""Independent evaluation of a G1 policy (DECISIONS D20, PREREG addendum 7), in .venv-hum.

Deterministic policy (tanh of the mean), observation noise off, pushes off. Ten fixed commands, 10 s each, scored over
2 to 10 s:
  MJX     Playground's own env.step (the training simulator, float32)
  CPU     MuJoCo 3.4 C library (float64): the same compiled model, position targets written to ctrl and n_substeps calls of
          mj_step per control step, and the observation built by Playground's own _get_obs on mjx.put_data of the CPU state,
          so the policy sees exactly what the training code would compute from that state
Per command: fall (Playground's termination: torso upside down or a foot touching the other leg), mean |c_xy - v_xy| with
v from the pelvis velocimeter in the pelvis frame, mean |c_wz - gyro_z|. Trace check (as P4 for the Go2): max pelvis
position difference between MJX and CPU over the first 0.5 s at command (0.5, 0, 0).
usage: CUDA_VISIBLE_DEVICES=1 .venv-hum/bin/python humanoid/evaluate_g1.py humanoid/runs/<name>/final.pkl"""
import json, pathlib, pickle, sys
import numpy as np
import jax, jax.numpy as jp
import mujoco
from mujoco import mjx
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground import registry
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_g1  # noqa: E402

CMDS = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.3, 0.0), (0.0, -0.3, 0.0),
        (0.0, 0.0, 0.5), (0.0, 0.0, -0.5), (0.5, 0.0, 0.5), (0.3, 0.2, 0.0)]
T_S, WARM_S = 10.0, 2.0


def load(pkl):
    ck = pickle.load(open(pkl, 'rb'))
    cfg = registry.get_default_config(train_g1.ENV); cfg.noise_config.level = 0.0; cfg.push_config.enable = False
    env = train_g1.load(ck['no_linvel'], cfg)
    obs_size = {k: v for k, v in env.observation_size.items()}
    net = ppo_networks.make_ppo_networks(obs_size, env.action_size, preprocess_observations_fn=running_statistics.normalize,
                                         **ck['net'])
    infer = jax.jit(ppo_networks.make_inference_fn(net)(ck['params'][:2], deterministic=True))
    return env, infer, ck


def start(env, cmd, key):
    s = jax.jit(env.reset)(key)
    info = dict(s.info); info['command'] = jp.asarray(cmd, jp.float32)
    obs = env._get_obs(s.data, info, jp.zeros(2, bool))
    return s.replace(info=info, obs=obs)


def mjx_rollout(env, infer, cmd, key):
    step = jax.jit(env.step); s = start(env, cmd, key); n = int(T_S / env.dt); log = []
    for i in range(n):
        a, _ = infer(s.obs, key); s = step(s, a)
        s = s.replace(info=dict(s.info) | dict(command=jp.asarray(cmd, jp.float32)))     # no resampling during the test
        log.append((np.asarray(s.data.qpos[:3]), np.asarray(env.get_local_linvel(s.data, 'pelvis')),
                    np.asarray(env.get_gyro(s.data, 'pelvis')), bool(s.done)))
        if bool(s.done):
            break
    return log


def cpu_start(env, s0):
    m = env.mj_model; d = mujoco.MjData(m)
    d.qpos[:] = np.asarray(s0.data.qpos); d.qvel[:] = np.asarray(s0.data.qvel); d.ctrl[:] = np.asarray(s0.data.ctrl)
    mujoco.mj_forward(m, d)
    return m, d


def reset_obs_diff(env, cmd, key):
    """Largest |CPU obs - MJX obs| at the reset state, over every observation key (addendum 7 smoke: <= 1e-5)."""
    s0 = start(env, cmd, key); m, d = cpu_start(env, s0)
    o = env._get_obs(mjx.put_data(m, d), dict(s0.info), jp.zeros(2, bool))
    return {k: float(np.max(np.abs(np.asarray(o[k]) - np.asarray(s0.obs[k])))) for k in s0.obs}


def cpu_rollout(env, infer, cmd, key):
    s0 = start(env, cmd, key); m, d = cpu_start(env, s0)
    info = dict(s0.info); obs_fn = jax.jit(lambda dd, inf: env._get_obs(dd, inf, jp.zeros(2, bool)))
    term_fn = jax.jit(env._get_termination)
    obs = s0.obs; n = int(T_S / env.dt); log = []; default = np.asarray(env._default_pose); scale = env._config.action_scale
    for i in range(n):
        a, _ = infer(obs, key); a = np.asarray(a)
        d.ctrl[:] = default + a * scale
        for _ in range(env.n_substeps):
            mujoco.mj_step(m, d)
        info['last_last_act'] = info['last_act']; info['last_act'] = jp.asarray(a)
        ph = info['phase'] + info['phase_dt']; info['phase'] = jp.fmod(ph + jp.pi, 2 * jp.pi) - jp.pi
        dd = mjx.put_data(m, d); obs = obs_fn(dd, info)
        done = bool(term_fn(dd))
        log.append((d.qpos[:3].copy(), np.asarray(env.get_local_linvel(dd, 'pelvis')), np.asarray(env.get_gyro(dd, 'pelvis')), done))
        if done:
            break
    return log


def score(log, cmd, dt):
    fell = any(x[3] for x in log); k0 = int(WARM_S / dt); rest = log[k0:]
    if fell or not rest:
        return dict(fell=fell, t_fall=len(log) * dt if fell else None, exy=None, ewz=None)
    v = np.array([x[1][:2] for x in rest]); w = np.array([x[2][2] for x in rest])
    return dict(fell=False, t_fall=None, exy=float(np.mean(np.linalg.norm(v - np.array(cmd[:2]), axis=1))),
                ewz=float(np.mean(np.abs(w - cmd[2]))))


def main(pkl, cmds=CMDS):
    env, infer, ck = load(pkl); key = jax.random.PRNGKey(0); res = dict(pkl=str(pkl), no_linvel=ck['no_linvel'], cmds={})
    res['reset_obs_maxdiff'] = reset_obs_diff(env, cmds[0], key); print('reset obs', res['reset_obs_maxdiff'], flush=True)
    for c in cmds:
        lm = mjx_rollout(env, infer, c, key); lc = cpu_rollout(env, infer, c, key)
        res['cmds'][str(c)] = dict(mjx=score(lm, c, env.dt), cpu=score(lc, c, env.dt))
        if c == (0.5, 0.0, 0.0):
            n = min(len(lm), len(lc), int(0.5 / env.dt))
            res['trace_pos_mm_0.5s'] = float(np.max(np.abs(np.array([x[0] for x in lm[:n]]) - np.array([x[0] for x in lc[:n]]))) * 1e3)
        print(c, res['cmds'][str(c)], flush=True)
    for sim in ('mjx', 'cpu'):
        r = [v[sim] for v in res['cmds'].values()]
        res[sim] = dict(falls=sum(x['fell'] for x in r),
                        exy_mean=float(np.mean([x['exy'] for x in r if x['exy'] is not None])) if any(x['exy'] is not None for x in r) else None,
                        ewz_mean=float(np.mean([x['ewz'] for x in r if x['ewz'] is not None])) if any(x['ewz'] is not None for x in r) else None)
    out = pathlib.Path(pkl).parent / ('evaluate.json' if len(cmds) == len(CMDS) else 'evaluate_smoke.json'); out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ('mjx', 'cpu', 'trace_pos_mm_0.5s', 'reset_obs_maxdiff') if k in res}, indent=1))
    return res


if __name__ == '__main__':
    main(sys.argv[1], CMDS[:int(sys.argv[2])] if len(sys.argv) > 2 else CMDS)
