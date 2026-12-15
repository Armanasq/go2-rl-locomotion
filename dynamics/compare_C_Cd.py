"""Same-seed reproducibility: C and Cd have the same configuration and seed 0 and differ in the number of evaluations, so in
when brax resets environments (C: 10 resets per evaluation, Cd: 1) and in the evaluation key stream. Known answers:
  R1 step-0 parameters are identical (same seed, same init, no update yet): max |dparam| = 0 exactly
  R2 both runs' checkpoints at 22 937 600 and 206 438 400 exist at the same step (hand: 10 and 90 epochs x 2 293 760)
measured: max |dparam| and relative norm at 22.9 M and at the end; CPU-evaluation mean speed error of both final policies
on the fixed 10 commands of module 16 (from validate.py's results.json if present).
usage: .venv-eval/bin/python dynamics/compare_C_Cd.py"""
import json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parent.parent / 'runs'


def params(p):
    z = np.load(p); return {k: z[k].astype(np.float64) for k in z.files if k in ('mean', 'std') or k[0] in 'Wb' and k[1:].isdigit()}


res = {}
for tag, c, d in (('step0', 'C/np/ckpt_00000000000.npz', 'Cd/np/ckpt_00000000000.npz'),
                  ('22.9M', 'C/np/ckpt_00022937600.npz', 'Cd/np/ckpt_00022937600.npz'),
                  ('final', 'C/np/ckpt_00206438400.npz', 'Cd/np/ckpt_00206438400.npz')):
    a, b = params(R / c), params(R / d); assert a.keys() == b.keys() and a, (sorted(a)[:5], sorted(b)[:5])
    diff = max(float(np.abs(a[k] - b[k]).max()) for k in a)
    rel = float(np.sqrt(sum(((a[k] - b[k]) ** 2).sum() for k in a)) / np.sqrt(sum((a[k] ** 2).sum() for k in a)))
    res[tag] = dict(max_abs_dparam=diff, rel_norm=rel, step_C=int(np.load(R / c)['step']), step_Cd=int(np.load(R / d)['step']))
res['R1_pass'] = res['step0']['max_abs_dparam'] == 0.0
res['R2_pass'] = res['22.9M']['step_C'] == res['22.9M']['step_Cd'] == 22937600 and res['final']['step_C'] == res['final']['step_Cd'] == 206438400
print(json.dumps(res, indent=1)); (R / 'Cd' / 'compare_C.json').write_text(json.dumps(res, indent=1))
