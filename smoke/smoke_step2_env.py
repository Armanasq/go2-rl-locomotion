"""Step 2 smoke of the MJX environment on GPU1 (Warp, repo model), end to end to a video.

Pass criteria, written before the first run:
  E1  known answer: one env reset at the keyframe with no position or velocity noise, action 0 for 5 s, follows the CPU
      trace of step 1 ('Kp 35, Kd 0.5, PD every 4 ms', smoke/step1_cpu_traces.npz) in base height to <= 1 mm at every
      policy step (the env yaws the start at random; on flat ground yaw cannot change the height).
  E2  64 envs with random actions U(-1, 1) for 250 policy steps (5 s): every observation, reward and metric finite; rewards
      >= 0 (P clips at 0); at least one termination (random actions should knock some robots over) and no termination at
      t = 0; observation sizes 48 and 80.
  E3  a video of env 0 under the random policy, MP4 < 6 MB, and a GIF.
Run 1 passed E1-E3 on broken physics: env construction gave Warp naconmax = 32 for the whole 64-env batch (it is a batch
budget, not per env), contacts were dropped ("broadphase overflow" printed and filtered out by my grep), robots fell through
the floor (63 of 64 'terminated' within 0.22 s) and metric means reached 1e15. Added before run 2:
  E2c over envs not yet terminated, max |qvel| < 100 and every metric mean |m| < 1e3;
  E2d the run log contains no 'overflow' warning from Warp (checked by the caller: grep -c 'overflow -' on the tee'd log).
usage: XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python smoke/smoke_step2_env.py"""
import json, pathlib, sys, time
import numpy as np
import jax, jax.numpy as jp
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import go2_env, render  # noqa: E402


def main():
    res = {}
    # E1
    env = go2_env.Go2Joystick(reset_xy=0.0, reset_vel=0.0, noise_level=0.0)
    reset = jax.jit(env.reset); step = jax.jit(env.step)
    s = reset(jax.random.PRNGKey(0)); z = [float(s.pipeline_state.qpos[2])]
    t0 = time.perf_counter()
    for _ in range(250):
        s = step(s, jp.zeros(12)); z.append(float(s.pipeline_state.qpos[2]))
    res['E1_wall_s'] = time.perf_counter() - t0
    tr = np.load(HERE / 'step1_cpu_traces.npz')['playground_go1_(Kp_35_Kd_0.5)_PD_every_4_ms']
    zc = np.r_[0.27, tr[9::10, 1]][: len(z)]          # CPU trace every 2 ms -> every 20 ms; t = 0 is the keyframe
    dz = np.abs(np.array(z) - zc) * 1e3
    res['E1_dz_max_mm'] = float(dz.max()); res['E1_pass'] = bool(dz.max() <= 1.0)
    print('E1', res['E1_dz_max_mm'], res['E1_pass'], flush=True)
    # E2
    n = 64
    vreset = jax.jit(jax.vmap(env.reset)); vstep = jax.jit(jax.vmap(env.step))
    env2 = go2_env.Go2Joystick(num_envs=n)
    vreset = jax.jit(jax.vmap(env2.reset)); vstep = jax.jit(jax.vmap(env2.step))
    s = vreset(jax.random.split(jax.random.PRNGKey(1), n))
    ok_shapes = s.obs['state'].shape == (n, 48) and s.obs['privileged_state'].shape == (n, 80)
    k = jax.random.PRNGKey(2); done_any = np.zeros(n, bool); first_done = np.full(n, -1); fin = True; rmin = np.inf
    Q0 = []; R = []; met = {}; qmax_live = 0.0
    for t in range(250):
        k, sk = jax.random.split(k)
        a = jax.random.uniform(sk, (n, 12), minval=-1, maxval=1)
        s = vstep(s, a)
        dn = np.asarray(s.done) > 0
        live = ~done_any
        if live.any():
            qmax_live = max(qmax_live, float(np.abs(np.asarray(s.pipeline_state.qvel))[live].max()))
        newly = dn & ~done_any; first_done[newly] = t; done_any |= dn
        fin &= bool(np.isfinite(np.asarray(s.obs['state'])).all() and np.isfinite(np.asarray(s.reward)).all())
        rmin = min(rmin, float(np.asarray(s.reward).min())); R.append(np.asarray(s.reward))
        for kk, v in s.metrics.items():
            met.setdefault(kk, []).append(float(np.asarray(v).mean()))
        if not done_any[0]:
            Q0.append(np.asarray(s.pipeline_state.qpos[0]))
    res |= dict(E2_shapes=bool(ok_shapes), E2_finite=fin, E2_reward_min=rmin, E2_n_terminated=int(done_any.sum()),
                E2_first_done_step_min=int(first_done[first_done >= 0].min()) if done_any.any() else None,
                E2_reward_mean=float(np.mean(R)), E2_metric_means={k_: float(np.mean(v)) for k_, v in met.items()})
    res['E2c_qvel_live_max'] = qmax_live
    res['E2c_pass'] = bool(qmax_live < 100 and all(abs(v) < 1e3 for v in res['E2_metric_means'].values()))
    res['E2_pass'] = bool(ok_shapes and fin and rmin >= 0 and done_any.any() and (first_done[done_any] > 0).all())
    print('E2', {k_: v for k_, v in res.items() if k_.startswith('E2') and k_ != 'E2_metric_means'}, flush=True)
    # E3: env 0 under the random policy (until it falls)
    vid = render.render_qpos(env2.mj, np.array(Q0), 50, HERE.parent / 'media/step2_random_policy.mp4',
                             gif=HERE.parent / 'media/step2_random_policy.gif',
                             overlay=lambda k_: f'random actions U(-1,1), t = {k_ * 0.02:.2f} s')
    res['E3'] = vid; res['E3_pass'] = bool(vid['mp4_mb'] < 6)
    print(json.dumps(res, indent=1)); (HERE / 'step2_env.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
