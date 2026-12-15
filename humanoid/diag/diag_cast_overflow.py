"""Find the source of 'RuntimeWarning: overflow encountered in cast' (jax abstract_arrays.py:135) in G1 training logs.
Traces (lowers, does not run) each piece train_g1.py jits, on CPU, with that warning turned into an error, and prints the
stack frame outside jax/numpy where it starts and the offending value and dtype. CPU only; touches no GPU and no files."""
import os, sys, traceback, warnings
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np, jax, jax.numpy as jp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from mujoco_playground import registry
ENV = 'G1JoystickFlatTerrain'
orig = np.asarray
def report(name, fn):
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        try:
            fn(); print(f'{name}: no overflow warning')
        except RuntimeWarning as e:
            tb = traceback.extract_tb(sys.exc_info()[2])
            own = [f for f in tb if 'jax/_src' not in f.filename and 'numpy' not in f.filename]
            print(f'{name}: {e}')
            for f in own[-4:]: print(f'   {f.filename.split("site-packages/")[-1]}:{f.lineno}  {f.line}')
            fr = sys.exc_info()[2]
            while fr.tb_next: fr = fr.tb_next
            loc = fr.tb_frame.f_locals; print('   value:', repr(loc.get('x'))[:120], 'dtype:', loc.get('dtype'))
env = registry.load(ENV, config=registry.get_default_config(ENV))
key = jax.random.PRNGKey(0)
report('env.reset', lambda: jax.jit(env.reset).lower(key))
st = jax.eval_shape(env.reset, key)
report('env.step', lambda: jax.jit(env.step).lower(st, jp.zeros(env.action_size)))
rand = registry.get_domain_randomizer(ENV)
report('randomizer', lambda: jax.jit(lambda k: rand(env.mjx_model, k)).lower(jax.random.split(key, 4)))

# Effect test: what the cast yields in float32, and whether 200 env steps (zero action) leave any non-finite value in the
# state, observations, reward or contact distances.
if '--effect' in sys.argv:
    print('float32 cast of finfo(float64).max ->', jp.where(jp.array([jp.inf], jp.float32) > 0, jp.finfo(float).max, 0.).dtype,
          jp.where(jp.array([True]), jp.finfo(float).max, jp.zeros(1, jp.float32)))
    warnings.simplefilter('ignore', RuntimeWarning)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    s = reset(key); a = jp.zeros(env.action_size); bad = []; ninf_dist = 0
    for t in range(200):
        s = step(s, a)
        leaves = jax.tree_util.tree_leaves((s.data.qpos, s.data.qvel, s.obs, s.reward))
        if not all(bool(jp.all(jp.isfinite(x))) for x in leaves): bad.append(t)
        ninf_dist = max(ninf_dist, int(jp.sum(jp.isinf(s.data._impl.contact.dist))) if hasattr(s.data, '_impl') else int(jp.sum(jp.isinf(s.data.contact.dist))))
    print('steps with non-finite state/obs/reward:', len(bad), bad[:5], '| max inf contact dists in a step:', ninf_dist,
          '| done:', float(s.done), 'pelvis z:', float(s.data.qpos[2]))
