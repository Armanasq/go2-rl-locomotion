"""D0, resolved by test. The bitwise-rollout form of D0 cannot pass on this GPU: the registered env run twice gives
different qpos (4.4e-4 m after 100 steps: Warp's contact and constraint kernels accumulate with atomics, so the sum order
varies). Replacement criterion, written before this run: with DR off, the edited env's jitted reset and step lower to the
same StableHLO text as the registered env (smoke/go2_env_at_prereg.py), after removing location metadata. Equal programs on
equal inputs = the same MDP; the run-to-run noise is the same for both.
Known answer for the comparison itself (negative control): the edited env with dr_mass=(0, 0) must lower to DIFFERENT text."""
import importlib.util, json, pathlib, re, sys
import jax, jax.numpy as jp
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import go2_env  # noqa: E402
spec = importlib.util.spec_from_file_location('go2_env_prereg', HERE / 'go2_env_at_prereg.py')
E0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(E0)

def text(mod, **kw):
    env = mod.Go2Joystick(**kw); k = jax.random.PRNGKey(0)
    r = jax.jit(env.reset).lower(k); s = jax.jit(env.reset)(k)
    st = jax.jit(env.step).lower(s, jp.zeros(12))
    clean = lambda t: re.sub(r'loc\([^)]*\)|#loc\d*|module @\S+', '', t)
    return clean(r.as_text()), clean(st.as_text())
a, b, c = text(E0), text(go2_env), text(go2_env, dr_mass=(0.0, 0.0))
res = dict(reset_equal=a[0] == b[0], step_equal=a[1] == b[1], len_step=len(a[1]),
           control_differs=(a[1] != c[1]) or (a[0] != c[0]))
res['D0_pass'] = bool(res['reset_equal'] and res['step_equal'] and res['control_differs'])
print(json.dumps(res)); (HERE / 'step4_dr_d0hlo.json').write_text(json.dumps(res, indent=1))
