"""E2e, added after E2 failed ("at least one termination" under random actions: 0 of 64 fell in 5 s). Tests the env's
termination wiring directly. Criteria written before the run: (a) a robot placed rolled 90 deg (tilt > 60 deg) is done after
its first step; (b) one placed with the base at 0.12 m (< 0.15 m) is done after its first step; (c) the upright keyframe
with action 0 is not done after 1 step and 50 steps.
usage: XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=1 .venv-rl/bin/python smoke/smoke_step2_termination.py"""
import json, math, pathlib, sys
import jax, jax.numpy as jp
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import go2_env  # noqa: E402

env = go2_env.Go2Joystick(reset_xy=0.0, reset_vel=0.0, noise_level=0.0)
reset, step = jax.jit(env.reset), jax.jit(env.step)
s0 = reset(jax.random.PRNGKey(0)); res = {}
roll = s0.pipeline_state.replace(qpos=s0.pipeline_state.qpos.at[3:7].set(jp.array([math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0])).at[2].set(0.3))
res['a_roll90_done'] = float(step(s0.replace(pipeline_state=roll), jp.zeros(12)).done)
low = s0.pipeline_state.replace(qpos=s0.pipeline_state.qpos.at[2].set(0.12))
res['b_low_done'] = float(step(s0.replace(pipeline_state=low), jp.zeros(12)).done)
s = step(s0, jp.zeros(12)); res['c_upright_done_1'] = float(s.done)
for _ in range(49):
    s = step(s, jp.zeros(12))
res['c_upright_done_50'] = float(s.done)
res['pass'] = res['a_roll90_done'] == 1 and res['b_low_done'] == 1 and res['c_upright_done_1'] == 0 and res['c_upright_done_50'] == 0
print(json.dumps(res)); (HERE / 'step2_termination.json').write_text(json.dumps(res, indent=1))
