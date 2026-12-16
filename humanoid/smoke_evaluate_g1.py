"""Smoke test for evaluate_g1.py (PREREG addendum 7), on a real checkpoint of the real training code, GPU1.
Criteria, written before the first run (15:50Z, 15 Dec):
  E1  CPU observation at the reset state equals Playground's MJX observation within 1e-5 for every key (registered)
  E2  known answer, kinematics: on the CPU rollout the pelvis velocimeter, rotated to the world by the site frame, equals
      the finite difference of the site position over one physics step, (p1 - p0) / 0.002 s, within 0.01 m/s (the
      difference is O(dt * w^2 * r), under 3e-3 m/s for w = 5 rad/s and r = 0.1 m). 50 physics steps under the policy
  E3  end to end: evaluate_smoke.json holds the 3 commands with MJX and CPU scores, the trace number, and E1's numbers
usage: CUDA_VISIBLE_DEVICES=1 .venv-hum/bin/python humanoid/smoke_evaluate_g1.py humanoid/runs/G1_smoke2/final.pkl"""
import json, math, pathlib, sys
import numpy as np
import jax
import mujoco
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_g1 as E  # noqa: E402


def velocimeter_check(env, infer, key, n=50):
    s0 = E.start(env, (0.5, 0.0, 0.0), key); m, d = E.cpu_start(env, s0)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'imu_in_pelvis')
    sen = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, 'local_linvel_pelvis'); adr = m.sensor_adr[sen]
    a, _ = infer(s0.obs, key); d.ctrl[:] = np.asarray(env._default_pose) + np.asarray(a) * env._config.action_scale
    err = []
    for _ in range(n):
        mujoco.mj_forward(m, d); p0 = d.site_xpos[sid].copy()
        mujoco.mj_step(m, d); mujoco.mj_forward(m, d)
        v = d.site_xmat[sid].reshape(3, 3) @ d.sensordata[adr:adr + 3]
        err.append(np.max(np.abs((d.site_xpos[sid] - p0) / m.opt.timestep - v)))
    return float(max(err)), float(np.linalg.norm(v))


def main(pkl, out_json=None):
    out = {}
    env, infer, ck = E.load(pkl); key = jax.random.PRNGKey(0)
    e2, speed = velocimeter_check(env, infer, key)
    out['E2'] = dict(max_err=e2, final_speed=speed, pass_=e2 <= 0.01)
    res = E.main(pkl, [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0)])
    d1 = res['reset_obs_maxdiff']; out['E1'] = dict(maxdiff=d1, pass_=all(v <= 1e-5 for v in d1.values()))
    j = json.loads((pathlib.Path(pkl).parent / 'evaluate_smoke.json').read_text())
    ok = (len(j['cmds']) == 3 and all({'mjx', 'cpu'} <= set(v) for v in j['cmds'].values())
          and 'trace_pos_mm_0.5s' in j and math.isfinite(j['trace_pos_mm_0.5s']) and 'reset_obs_maxdiff' in j)
    out['E3'] = dict(pass_=bool(ok), trace_pos_mm=j.get('trace_pos_mm_0.5s'))
    out['pass_'] = all(out[k]['pass_'] for k in ('E1', 'E2', 'E3'))
    # DECISIONS D23: E1 waived for the critic-only privileged_state (cause found by test); the policy observation still <= 1e-5
    out['E1_policy_obs_pass'] = bool(d1['state'] <= 1e-5)
    out['pass_with_D23_waiver'] = bool(out['E1_policy_obs_pass'] and out['E2']['pass_'] and out['E3']['pass_'])
    pathlib.Path(out_json or HERE / 'smoke_evaluate_g1.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)); print('SMOKE', 'PASS' if out['pass_'] else 'FAIL')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
