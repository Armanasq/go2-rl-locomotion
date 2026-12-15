"""Step 2 check of the contact flag the reward uses (foot sphere centre below CONTACT_Z = 27 mm) against MuJoCo's contact
force (independent: sim.contacts, normal force above 1 N), on module 09's trot at 0.5 m/s, 3 s, repo scene.xml.

Pass criterion, written before the first run: the two flags agree on >= 95 % of foot-ticks over the last 2 s, and the
height flag never says "contact" while the measured normal force is 0 for more than 2 consecutive ticks (a flag that
lags touchdown by a tick or two is acceptable for air-time bookkeeping; a flag that is wrong for a whole swing is not).
usage: .venv-eval/bin/python smoke/smoke_step2_contact.py"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from paths import MODULES  # noqa: E402
ROOT = MODULES
for p in (ROOT, ROOT / 'm16_learning', ROOT / 'm09_locomotion'):
    sys.path.insert(0, str(p))
import learning as Lr  # noqa: E402
import sim  # noqa: E402
CONTACT_Z = 0.022 + 0.001    # run 2: foot radius + geom margin (go2.xml default class go2: margin 0.001). MuJoCo creates a
                             # contact only when the signed distance < margin, i.e. sphere centre below 23 mm. Run 1 used
                             # 0.022 + 0.005 (27 mm, my guess) and FAILED: agreement 0.906, 18 ticks of false contact.
SWEEP = (0.020, 0.021, 0.022, 0.023, 0.024, 0.025, 0.027, 0.030)


def main():
    m, d = sim.load(); rows = []

    def on_step(m_, d_):
        rows.append((d_.time, *sim.foot_positions(m_, d_)[:, 2], *sim.foot_forces(m_, d_)[:, 2]))
    Lr.rollout(m, d, None, Lr.rate_limited([(3.0, (0.5, 0, 0))]), 3.0, expert=Lr.Expert(m), on_step=on_step)
    a = np.array(rows); a = a[a[:, 0] > 1.0]
    zf, fz = a[:, 1:5], a[:, 5:9]
    h = zf < CONTACT_Z; f = fz > 1.0
    agree = float((h == f).mean())
    # longest run of "height says contact, force is zero"
    bad = h & (fz <= 0.0); run = 0; longest = 0
    for leg in range(4):
        run = 0
        for v in bad[:, leg]:
            run = run + 1 if v else 0; longest = max(longest, run)
    res = dict(agree=agree, longest_false_contact_ticks=int(longest), n_foot_ticks=int(h.size),
               stance_z_mm_median=float(np.median(zf[f]) * 1e3), swing_z_mm_p10=float(np.percentile(zf[~f], 10) * 1e3),
               pass_=bool(agree >= 0.95 and longest <= 2))
    res['sweep_agree'] = {f'{t*1e3:.0f} mm': float(((zf < t) == f).mean()) for t in SWEEP}
    print(json.dumps(res, indent=1)); (HERE / 'step2_contact.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
