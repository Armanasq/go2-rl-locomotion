"""Smoke check for terrain seeds (TERRAIN_VERSION 2). Known answers, by hand from the definitions in terrain.py:
  T1 every kind gives 5 distinct height fields for seeds 0..4
  T2 slope 10 deg, seed 4: foot of the slope at x0 = 0.5 + 0.3 = 0.8 m, so H(x=2.0) = 1.2 tan 10 deg = 0.21159 m
  T3 step 6 cm, seed 2: edge at 1.15 m, so H(1.14) = 0 and H(1.16) = 0.06
usage: .venv-eval/bin/python dynamics/smoke_terrain_seeds.py"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import terrain as TR, battery as B  # noqa: E402

res = {}
dup = []
for kind, lvl in B.TERRAINS:
    Hs = [TR.height(kind, lvl, s)[2] for s in range(5)]
    if any(np.array_equal(Hs[i], Hs[j]) for i in range(5) for j in range(i + 1, 5)):
        dup.append([kind, lvl])
res['T1'] = dict(duplicate_seed_fields=dup, pass_=not dup)
xs, ys, H = TR.height('slope', 10, 4); i = int(np.argmin(np.abs(xs - 2.0)))
res['T2'] = dict(x=float(xs[i]), H=float(H[0, i]) if H.shape[1] == len(xs) else float(H[i, 0]), want=1.2 * np.tan(np.deg2rad(10)))
res['T2']['pass_'] = abs(res['T2']['H'] - res['T2']['want']) < 1e-9
xs, ys, H = TR.height('step', 0.06, 2); row = H[0] if H.shape[1] == len(xs) else H[:, 0]
a, b = int(np.argmin(np.abs(xs - 1.14))), int(np.argmin(np.abs(xs - 1.16)))
res['T3'] = dict(x=[float(xs[a]), float(xs[b])], H=[float(row[a]), float(row[b])], pass_=row[a] == 0 and abs(row[b] - 0.06) < 1e-12)
res['all_pass'] = all(v['pass_'] for v in res.values())
print(json.dumps(res, indent=1, default=float)); (HERE / 'smoke_terrain_seeds.json').write_text(json.dumps(res, indent=1, default=float))
