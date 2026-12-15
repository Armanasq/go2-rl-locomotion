"""Test for the E1 FAIL cause (accelerometer differs at reset because qacc differs). Hypothesis: Newton with 3 iterations
and no warm start stops at different approximate solutions in MJX and in the C library. Prediction: with 200 iterations
both converge and qacc agrees to float32 precision (relative 1e-4); at 3 iterations the difference stays. CPU JAX."""
import copy, pathlib, sys
import numpy as np, jax
import mujoco
from mujoco import mjx
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evaluate_g1 as E
env, infer, ck = E.load(sys.argv[1]); s0 = E.start(env, (0.0, 0.0, 0.0), jax.random.PRNGKey(0))
for it, ls in ((3, 5), (200, 50)):
    m = copy.deepcopy(env.mj_model); m.opt.iterations = it; m.opt.ls_iterations = ls
    d = mujoco.MjData(m); d.qpos[:] = np.asarray(s0.data.qpos); d.qvel[:] = np.asarray(s0.data.qvel); d.ctrl[:] = np.asarray(s0.data.ctrl)
    mujoco.mj_forward(m, d)
    mx = mjx.put_model(m); dx = mjx.put_data(m, d); dx = jax.jit(mjx.forward)(mx, dx.replace(qacc_warmstart=dx.qacc_warmstart * 0))
    a, b = d.qacc, np.asarray(dx.qacc)
    print(f'iterations {it:3d}: ncon cpu {d.ncon}, max|qacc_cpu - qacc_mjx| {np.abs(a - b).max():.4e}, max|qacc| {np.abs(a).max():.3e}, '
          f'cpu solver iters {d.solver_niter[0]}')
print('reset qacc from Playground vs CPU 3-iteration:', np.abs(np.asarray(s0.data.qacc) - E.cpu_start(env, s0)[1].qacc).max())
