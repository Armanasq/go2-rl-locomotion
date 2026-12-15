"""Figures for site/pages/results.html.

results_terrain: battery test B4 (unseen terrain, PREREG addendum 5; dynamics/battery.py, dynamics/terrain.py) for the
final checkpoint of each run that has one evaluated: runs/<run>/battery/<last ckpt>/summary.json, where the last
checkpoint is the largest runs/<run>/ckpt_*.npz. A run whose final battery summary does not exist yet is left out and
named on stdout. Per terrain setting, the base x position at the end of the rollout (or at the fall) for each of the
5 seeds; falls are drawn as crosses. Reference: the commanded displacement, 9 s at 0.5 m/s = 4.5 m (battery.py B4
schedule: 1 s stand, then 9 s at vx 0.5 m/s, no rate limiter).

usage: .venv-eval/bin/python site/figscripts/results.py [run ...]   (default A3 B C D)
       .venv-eval/bin/python site/figscripts/results.py --smoke    (known answers; run first, after every change)"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dynamics'))
import style  # noqa: E402  (sets the shared rcParams)
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / 'figures' / 'site'
# version 1 B4 medians (m), 2 decimals, read from the v1 summaries before the D18 rerun: rough and step must be unchanged,
# and each v1 slope value equals the v2 seed-0 slope value (the foot of the slope stays at 0.5 m for seed 0)
V1_MEDIAN = {"A3": {"rough 0.01": 4.01, "rough 0.02": 3.61, "rough 0.03": 2.76, "rough 0.04": 1.63, "slope -15": 5.35, "slope -10": 5.32, "slope -5": 4.97, "slope 5": 3.14, "slope 10": 2.26, "slope 15": 1.51, "step 0.03": 4.01, "step 0.06": 1.24, "step 0.09": 1.07}, "B": {"rough 0.01": 4.16, "rough 0.02": 3.61, "rough 0.03": 2.77, "rough 0.04": 1.21, "slope -15": 5.32, "slope -10": 5.05, "slope -5": 4.81, "slope 5": 3.53, "slope 10": 2.54, "slope 15": 1.26, "step 0.03": 4.12, "step 0.06": 1.1, "step 0.09": 1.09}, "C": {"rough 0.01": 4.38, "rough 0.02": 4.2, "rough 0.03": 2.63, "rough 0.04": 1.21, "slope -15": 4.91, "slope -10": 4.91, "slope -5": 4.87, "slope 5": 3.8, "slope 10": 3.3, "slope 15": 2.44, "step 0.03": 4.25, "step 0.06": 1.1, "step 0.09": 1.09}, "D": {"rough 0.01": 4.39, "rough 0.02": 3.94, "rough 0.03": 2.59, "rough 0.04": 1.66, "slope -15": 5.08, "slope -10": 4.95, "slope -5": 4.87, "slope 5": 3.96, "slope 10": 3.01, "slope 15": 0.81, "step 0.03": 4.35, "step 0.06": 1.2, "step 0.09": 1.11}}
SETTINGS = ([('rough', h) for h in (0.01, 0.02, 0.03, 0.04)] + [('slope', s) for s in (-15, -10, -5, 5, 10, 15)]
            + [('step', h) for h in (0.03, 0.06, 0.09)])


def label(kind, lvl):
    if kind == 'rough':
        return f'rough\n{lvl * 100:.0f} cm RMS'
    if kind == 'slope':
        return f'slope\n{lvl:+d}°'
    return f'step\n{lvl * 100:.0f} cm'


def final_summary(run):
    ck = sorted((ROOT / 'runs' / run).glob('ckpt_*.npz'))
    if not ck:
        return None, None
    p = ROOT / 'runs' / run / 'battery' / ck[-1].stem / 'summary.json'
    return (json.loads(p.read_text()), p) if p.exists() else (None, p)


def main():
    runs = sys.argv[1:] or ['A3', 'B', 'C', 'D']
    data, report = {}, {}
    for r in runs:
        s, p = final_summary(r)
        if s is None:
            print(f'{r}: no final battery summary ({p}), left out'); continue
        assert s.get('B4_terrain_version') == 2, (r, s.get('B4_terrain_version'))   # D18: v1 slope seeds were identical
        rows = s['B4']
        assert len(rows) == 65, (r, len(rows))           # 13 settings x 5 seeds (battery.py TERRAINS)
        data[r] = rows
        report[r] = dict(source=str(p.relative_to(ROOT)), step=s['step'], settings={})
        for kind, lvl in SETTINGS:
            sel = [x for x in rows if x['kind'] == kind and x['level'] == lvl]
            assert len(sel) == 5, (r, kind, lvl)
            xs = [x['x'] for x in sel]
            report[r]['settings'][f'{kind} {lvl}'] = dict(falls=sum(x['fell_t'] is not None for x in sel),
                                                         x_min=min(xs), x_median=float(np.median(xs)), x_max=max(xs))
    fig, ax = plt.subplots(figsize=(11, 3.9))
    n = len(data); w = 0.62
    for i, (r, rows) in enumerate(data.items()):
        off = (i - (n - 1) / 2) * w / max(n, 1)
        c = style.RUN_COLOR[r]
        for j, (kind, lvl) in enumerate(SETTINGS):
            sel = [x for x in rows if x['kind'] == kind and x['level'] == lvl]
            ok = [x['x'] for x in sel if x['fell_t'] is None]; fell = [x['x'] for x in sel if x['fell_t'] is not None]
            jit = np.linspace(-0.035, 0.035, 5)
            ax.scatter(j + off + jit[:len(ok)], ok, s=14, color=c, alpha=0.85, lw=0, label=f'run {r}' if j == 0 else None)
            if fell:
                ax.scatter(j + off + jit[:len(fell)], fell, s=34, marker='x', color=c, lw=1.4,
                           label=f'run {r}, fell' if not any(t.get_label() == f'run {r}, fell' for t in ax.collections) else None)
    ax.axhline(4.5, color=style.INK2, lw=1, ls='--')
    ax.text(len(SETTINGS) - 0.45, 4.55, 'commanded 4.5 m', ha='right', va='bottom', fontsize=7.5, color=style.INK2)
    for b in (3.5, 9.5):
        ax.axvline(b, color=style.GRID, lw=1)
    ax.set_xticks(range(len(SETTINGS)), [label(*s) for s in SETTINGS], fontsize=7.5)
    ax.set_xlim(-0.6, len(SETTINGS) - 0.4); ax.set_ylim(0, 5.8)
    ax.set_ylabel('base x after 10 s or at the fall (m)')
    ax.set_title('Unseen terrain (battery B4), final checkpoints, 5 seeds per setting, command 0.5 m/s forward')
    ax.legend(loc='lower left', ncol=2 * n, fontsize=7.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'results_terrain.png'); fig.savefig(OUT / 'results_terrain.svg'); plt.close(fig)
    print(json.dumps(report, indent=1))


def smoke():
    """Smoke test, criteria written before the first run:
    (0) every summary read carries B4_terrain_version 2 (terrain.py v2: the foot of the slope moves with the seed; v1's
        five slope seeds were one rollout, DECISIONS D18);
    (1) 65 B4 rows per final summary (13 settings x 5 seeds, battery.py TERRAINS);
    (2) fall counts equal the hand count read from the v2 summaries (A3: rough 3 cm 2, rough 4 cm 1, slope -15 1;
        B: rough 4 cm 2, step 6 cm 1; C: rough 3 cm 1, rough 4 cm 1; D: rough 3 cm 2, rough 4 cm 1; all else 0);
    (2b) rough and step fields are unchanged by construction: their medians equal version 1's (V1_MEDIAN, 2 decimals);
    (2c) known answer: seed 0's slope starts at x0 = 0.5 m in both versions, so its distance equals version 1's slope
         value (V1_MEDIAN, where all five v1 seeds were equal); the five v2 slope seeds are not all equal;
    (3) the robot starts at x = 0 (keyframe), so base x is the distance made good and 4.5 m = 9 s x 0.5 m/s;
    (4) B5 check. The first battery.py set the floor's friction for B5; the foot geoms have contact priority 1 and the
        floor 0, so foot-floor contacts kept the foot's 0.8 (the summaries were identical across mu). battery.py now sets
        the foot friction (battery.foot_ids). Measured here, contact friction of every foot-floor contact after 0.4 s of
        standing: (a) floor set to mu -> 0.8 every time (the old bug); (b) feet set to mu through battery.foot_ids ->
        exactly mu, for mu 0.25, 0.5, 1.0; (c) every final summary says B5_friction_set_on == 'feet' and its B5 results
        differ across mu."""
    import mujoco
    sys.path.insert(0, str(ROOT)); import go2_model  # noqa: E402
    hand = {'A3': {'rough 0.03': 2, 'rough 0.04': 1, 'slope -15': 1}, 'B': {'rough 0.04': 2, 'step 0.06': 1},
            'C': {'rough 0.03': 1, 'rough 0.04': 1}, 'D': {'rough 0.03': 2, 'rough 0.04': 1}}
    for r, exp in hand.items():
        s, _ = final_summary(r)
        assert s.get('B4_terrain_version') == 2, r
        assert len(s['B4']) == 65
        got = {}
        for x in s['B4']:
            if x['fell_t'] is not None:
                k = f"{x['kind']} {x['level']}"; got[k] = got.get(k, 0) + 1
        assert got == exp, (r, got, exp)
        for kind, lvl in SETTINGS:
            k = f'{kind} {lvl}'; xs = [x['x'] for x in s['B4'] if x['kind'] == kind and x['level'] == lvl]
            if kind in ('rough', 'step'):
                assert round(float(np.median(xs)), 2) == V1_MEDIAN[r][k], (r, k, np.median(xs))
            else:
                x0 = [x['x'] for x in s['B4'] if x['kind'] == kind and x['level'] == lvl and x['seed'] == 0][0]
                assert round(x0, 2) == V1_MEDIAN[r][k], (r, k, x0)
                assert len({round(v, 4) for v in xs}) > 1, (r, k, xs)
    print('B4 v2: version, row counts, fall counts, unchanged rough/step medians, seed-0 slope = v1, distinct slope seeds: ok')
    m = go2_model.model('repo'); assert float(m.key_qpos[0][0]) == 0.0
    import battery  # dynamics/battery.py (on sys.path)

    def contact_mu(set_on, mu):
        m = go2_model.model('repo'); fid = m.geom('floor').id
        if set_on == 'floor':
            m.geom_friction[fid, 0] = mu
        else:
            m.geom_friction[battery.foot_ids(m), 0] = mu
        feet = {m.geom(f).id for f in ('FL', 'FR', 'RL', 'RR')}
        d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
        for _ in range(200):
            mujoco.mj_step(m, d)
        return sorted({round(float(d.contact[i].friction[0]), 6) for i in range(d.ncon)
                       if fid in (d.contact[i].geom1, d.contact[i].geom2) and {d.contact[i].geom1, d.contact[i].geom2} & feet})
    for mu in (0.25, 0.5, 1.0):
        fl, ft = contact_mu('floor', mu), contact_mu('feet', mu)
        print(f'mu {mu}: floor set -> contact {fl}; feet set -> contact {ft}')
        assert fl == [0.8] and ft == [mu], (mu, fl, ft)
    for r in ('A3', 'B', 'C', 'D'):
        s, _ = final_summary(r)
        assert s.get('B5_friction_set_on') == 'feet', r
        assert len({json.dumps(x['segments']) for x in s['B5']}) == 3, r
    print('SMOKE PASS')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--smoke']:
        smoke()
    else:
        main()
