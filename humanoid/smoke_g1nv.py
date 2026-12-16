"""G1nv smoke (DECISIONS D26), on the G1nv smoke checkpoint of the real training code. Criteria written in D26 before running:
  S1  the first policy layer of the G1nv checkpoint has 3 fewer inputs than G1's final.pkl, and the G1nv 'state'
      observation equals G1's 'state' without its first 3 numbers, exactly, at the same reset key
  S2  addendum 7's evaluation smoke (smoke_evaluate_g1.py) on the G1nv checkpoint: E1 on the policy observation <= 1e-5,
      E2 and E3 PASS; written to humanoid/smoke_evaluate_g1nv.json
usage: CUDA_VISIBLE_DEVICES=1 .venv-hum/bin/python humanoid/smoke_g1nv.py humanoid/runs/G1nv_smoke/final.pkl"""
import json, pathlib, pickle, sys
import numpy as np
import jax
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_g1 as T  # noqa: E402
import smoke_evaluate_g1 as SE  # noqa: E402


def first_layer_inputs(pkl):
    ck = pickle.load(open(pkl, 'rb')); assert ck['no_linvel'] == ('G1nv' in str(pkl))
    pol = ck['params'][1]['params']                          # brax PPO params: (normalizer, policy, value)
    k = sorted(pol)[0]; return int(np.asarray(pol[k]['kernel']).shape[0])


def main(pkl):
    out = {}
    n_g1, n_nv = first_layer_inputs(HERE / 'runs' / 'G1' / 'final.pkl'), first_layer_inputs(pkl)
    key = jax.random.PRNGKey(0)
    o_g1 = np.asarray(jax.jit(T.load(False).reset)(key).obs['state'])
    o_nv = np.asarray(jax.jit(T.load(True).reset)(key).obs['state'])
    out['S1'] = dict(inputs_G1=n_g1, inputs_G1nv=n_nv, state_len_G1=len(o_g1), state_len_G1nv=len(o_nv),
                     state_maxdiff=float(np.abs(o_g1[3:] - o_nv).max()) if len(o_g1) == len(o_nv) + 3 else None)
    out['S1']['pass_'] = (n_g1 - n_nv == 3 and n_g1 == len(o_g1) and n_nv == len(o_nv) and out['S1']['state_maxdiff'] == 0.0)
    print('S1', out['S1'])
    SE.main(pkl, HERE / 'smoke_evaluate_g1nv.json')
    e = json.loads((HERE / 'smoke_evaluate_g1nv.json').read_text())
    out['S2'] = dict(E1_policy_obs=e['E1']['maxdiff']['state'], E2=e['E2']['pass_'], E3=e['E3']['pass_'],
                     pass_=bool(e['pass_with_D23_waiver']))
    out['pass_'] = out['S1']['pass_'] and out['S2']['pass_']
    (HERE / 'smoke_g1nv.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    print('G1nv SMOKE', 'PASS' if out['pass_'] else 'FAIL')


if __name__ == '__main__':
    main(sys.argv[1])
