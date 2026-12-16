"""PREREG addendum 6, across seeds: C (C, C_s1, C_s2), N (N_s0..2) and NH (NH_s0..2).
Per run: P1 to P4 (results.json), addendum 3's deadband criterion C-D (runs/<run>/extend.json), push threshold and terrain
survival from the final battery (runs/<run>/battery/final/summary.json, or C's last checkpoint).
Per group: mean, sample standard deviation and range of P2, push threshold and terrain survival. H1 = mean(N) - mean(C)
and H2 = mean(NH) - mean(N) in P2, each with whether the seed ranges overlap. No significance test (three seeds).
Known answer before use: on run C the deadband check must give REPORT's verdict (C-D FAIL, only turning in place at
|wz| 0.2 and 0.4 failing). Writes seeds.json.
usage: .venv-eval/bin/python analyse_seeds.py"""
import json, pathlib, statistics as st, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'dynamics'))
import style as S  # noqa: E402

GROUPS = dict(C=['C', 'C_s1', 'C_s2'], N=['N_s0', 'N_s1', 'N_s2'], NH=['NH_s0', 'NH_s1', 'NH_s2'])
AXES = dict(E1=(0, 'vx', 0.1), E2=(1, 'vy', 0.1), E3=(2, 'wz', 0.2))


def deadband(run):
    """Addendum 3 C-D: every grid command with |c| >= 0.1 m/s (E1, E2) or >= 0.2 rad/s (E3): no fall and
    steady error <= max(0.05, 0.2 |c|). Returns (pass, failing rows as (axis, command, measured))."""
    d = json.loads((HERE / 'runs' / run / 'extend.json').read_text()); bad = []
    for ax, (i, key, lo) in AXES.items():
        for r in d[ax]['rows']:
            c = r['cmd'][i]
            if abs(c) >= lo - 1e-9 and (r['fallen'] or abs(r[key] - c) > max(0.05, 0.2 * abs(c))):
                bad.append((ax, c, round(r[key], 3)))
    return not bad, bad


def battery_final(run):
    p = HERE / 'runs' / run / 'battery' / 'final' / 'summary.json'
    if not p.exists():                       # run C has only checkpoint batteries; its last one is the final policy
        p = sorted((HERE / 'runs' / run / 'battery').glob('ckpt_*/summary.json'))[-1]
    return json.loads(p.read_text()), p


def stats(x):
    return dict(values=[round(v, 4) for v in x], mean=round(st.mean(x), 4), sd=round(st.stdev(x), 4),
                range=[round(min(x), 4), round(max(x), 4)])


def main():
    ok, bad = deadband('C')
    turns = sorted({abs(c) for ax, c, _ in bad})
    known = dict(C_deadband_pass=ok, failing_axes=sorted({ax for ax, _, _ in bad}), failing_abs_wz=turns,
                 pass_=(not ok) and {ax for ax, _, _ in bad} == {'E3'} and turns == [0.2, 0.4])
    print('known answer', known)
    if not known['pass_']:
        sys.exit('known answer FAIL: deadband check does not reproduce REPORT for run C')
    R = json.loads((HERE / 'results.json').read_text())['runs']; out = dict(known_answer=known, runs={}, groups={})
    for g, runs in GROUPS.items():
        for r in runs:
            s, p = battery_final(r); okd, badd = deadband(r)
            out['runs'][r] = dict(P1_P4=R[r]['all_pass'], P2=R[r]['fixed']['exy_mean'], deadband_pass=okd, deadband_fail=badd,
                                  push=S.push_threshold(s), terrain=S.terrain_survival(s), battery=str(p.relative_to(HERE)))
        rows = [out['runs'][r] for r in runs]
        out['groups'][g] = dict(P2=stats([x['P2'] for x in rows]), push=stats([x['push'] for x in rows]),
                                terrain=stats([x['terrain'] for x in rows]),
                                seed_robust=all(x['P1_P4'] for x in rows))
    G = out['groups']
    def cmp(a, b):
        ra, rb = G[a]['P2']['range'], G[b]['P2']['range']
        return dict(effect=round(G[b]['P2']['mean'] - G[a]['P2']['mean'], 4), ranges_overlap=ra[0] <= rb[1] and rb[0] <= ra[1])
    out['H1_N_minus_C'] = cmp('C', 'N'); out['H2_NH_minus_N'] = cmp('N', 'NH')
    for r, x in out['runs'].items():
        print(f"{r:6s} P1-P4 {x['P1_P4']!s:5s} P2 {x['P2']:.4f} deadband {'PASS' if x['deadband_pass'] else 'FAIL'} "
              f"{x['deadband_fail']} push {x['push']} terrain {x['terrain']:.3f}")
    for g, x in G.items():
        print(g, 'P2', x['P2'], '| push', x['push'], '| terrain', x['terrain'], '| seed-robust', x['seed_robust'])
    print('H1', out['H1_N_minus_C'], 'H2', out['H2_NH_minus_N'])
    (HERE / 'seeds.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
