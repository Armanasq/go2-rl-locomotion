"""Smoke test of MuJoCo Playground's G1 joystick environment in .venv-hum (CPU JAX), before any training (DECISIONS D20).
Pass criteria, written before running:
  H1 compiled total mass = sum of <inertial mass> over the XML files the scene includes, read with ElementTree (1e-9 kg)
  H2 action size = number of actuators in those files
  H3 400 steps with uniform random actions in [-1, 1] from 8 seeds: qacc, observations and rewards stay finite
  H4 the overflow warning seen in the first smoke run comes from MJX 3.4 collision_convex.py:717, where
     jp.finfo(float).max (float64) is cast to float32 and becomes inf, so the line maps inf to inf. Known answer:
     np.float32(np.finfo(np.float64).max) == inf. H3 is the test that the inf does not reach the dynamics; contacts with
     infinite distance must be inactive (dist > 0)
usage: JAX_PLATFORMS=cpu .venv-hum/bin/python humanoid/smoke_g1_env.py"""
import json, pathlib, warnings, xml.etree.ElementTree as ET
import numpy as np
import jax, jax.numpy as jp
from mujoco_playground import registry
from mujoco_playground._src.locomotion.g1 import g1_constants as GC

res = {}
env = registry.load('G1JoystickFlatTerrain'); xmlp = GC.FEET_ONLY_FLAT_TERRAIN_XML
files = [xmlp] + [xmlp.parent / i.get('file') for i in ET.parse(xmlp).getroot().iter('include')]
mass = sum(float(i.get('mass')) for f in files for i in ET.parse(f).getroot().iter('inertial') if i.get('mass'))
acts = sum(1 for f in files for a in ET.parse(f).getroot().iter('actuator') for _ in a)
res['H1'] = dict(xml=mass, compiled=float(env.mj_model.body_subtreemass[0]), pass_=abs(mass - float(env.mj_model.body_subtreemass[0])) < 1e-9)
res['H2'] = dict(xml=acts, action_size=env.action_size, pass_=acts == env.action_size)
with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)
    res['H4'] = dict(f32_of_f64_max_is_inf=bool(np.isinf(np.float32(np.finfo(np.float64).max))))


def roll(seed):
    k = jax.random.PRNGKey(seed); s = env.reset(k); ok = True; inf_active = 0; n_inf = 0
    def body(c, k):
        s = c; a = jax.random.uniform(k, (env.action_size,), minval=-1, maxval=1); s = env.step(s, a)
        fin = jp.all(jp.isfinite(s.data.qacc)) & jp.all(jp.isfinite(s.obs['state'])) & jp.all(jp.isfinite(s.obs['privileged_state'])) & jp.isfinite(s.reward)
        d = s.data._impl.contact.dist if hasattr(s.data, '_impl') else s.data.contact.dist
        return s, (fin, jp.sum(jp.isinf(d)), jp.sum(jp.isinf(d) & (d < 0)))
    _, (fin, ninf, inf_act) = jax.lax.scan(body, s, jax.random.split(k, 400))
    return fin, ninf, inf_act


with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)          # H4's known cast, traced to its line above
    out = [jax.jit(roll)(s) for s in range(8)]
res['H3'] = dict(all_finite=bool(all(bool(f.all()) for f, _, _ in out)), inf_dist_contacts=int(sum(int(n.sum()) for _, n, _ in out)),
                 inf_dist_active=int(sum(int(x.sum()) for _, _, x in out)))
res['H3']['pass_'] = res['H3']['all_finite'] and res['H3']['inf_dist_active'] == 0
res['H4']['pass_'] = res['H4']['f32_of_f64_max_is_inf'] and res['H3']['pass_']
res['impl'] = str(registry.get_default_config('G1JoystickFlatTerrain').get('impl', 'jax'))
res['all_pass'] = all(v['pass_'] for v in res.values() if isinstance(v, dict))
print(json.dumps(res, indent=1, default=float))
(pathlib.Path(__file__).parent / 'smoke_g1_env.json').write_text(json.dumps(res, indent=1, default=float))
