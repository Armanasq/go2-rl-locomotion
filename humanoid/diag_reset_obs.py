"""Diagnosis of the G1 evaluation smoke's E1 FAIL (privileged_state differs by 0.589 at reset): which components differ.
Layout from Playground 0.1.0 g1/joystick.py _get_obs. Runs on CPU JAX (no GPU)."""
import pathlib, sys
import numpy as np, jax, jax.numpy as jp
from mujoco import mjx
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import evaluate_g1 as E
env, infer, ck = E.load(sys.argv[1]); key = jax.random.PRNGKey(0)
s0 = E.start(env, (0.0, 0.0, 0.0), key); m, d = E.cpu_start(env, s0)
o = env._get_obs(mjx.put_data(m, d), dict(s0.info), jp.zeros(2, bool))
a, b = np.asarray(o['privileged_state']), np.asarray(s0.obs['privileged_state'])
ns = np.asarray(s0.obs['state']).size
parts = [('state', ns), ('gyro', 3), ('accelerometer', 3), ('gravity', 3), ('linvel', 3), ('global_angvel', 3),
         ('joint_angles', 29), ('joint_vel', 29), ('root_height', 1), ('actuator_force', 29), ('contact', 2),
         ('feet_vel', 6), ('feet_air_time', 2)]
assert sum(n for _, n in parts) == a.size, (sum(n for _, n in parts), a.size)
i = 0
for name, n in parts:
    diff = np.abs(a[i:i + n] - b[i:i + n]); print(f'{name:15s} max diff {diff.max():.3e}  cpu {np.round(a[i:i+n][:4],4)}  mjx {np.round(b[i:i+n][:4],4)}'); i += n
print('qacc cpu', np.round(d.qacc[:6], 4)); print('qacc mjx', np.round(np.asarray(s0.data.qacc[:6]), 4))
print('ctrl equal', np.abs(d.ctrl - np.asarray(s0.data.ctrl)).max(), 'act force mjx max', np.abs(np.asarray(s0.data.actuator_force)).max())
