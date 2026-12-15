"""Figures for site/pages/failures.html, with the checks that must pass before they are drawn.

failures_margin: the gait-fixed reward test of DECISIONS D14. A3's policy is scored at the command c twice with the
  env's own reward code (smoke/diag_step4_reward_landscape.py): once commanded c (it undershoots) and once commanded a
  little higher (pcmd, so that it walks at c). Margin = total reward per 20 ms step of the second minus the first.
  Sources: smoke/diag_step4_reward_landscape_energy-0.0002_feet_clearance-0.5*{,_sigma0.1,_tracking_*_fine*}.json,
  key S.total_scaled_per_step. The sigma_f = 0.02 points exist only as numbers in DECISIONS D14 (their files were
  overwritten by the sigma_f = 0.01 check) and are drawn from there, marked as such.
failures_yaw: turning in place (PREREG addendum 1, E3) for runs A3, B, C and D: |measured - commanded| yaw rate against
  the registered band max(0.05, 0.2 |c|). Source: runs/<run>/extend.json, E3.rows.

Checks (written before the first run; the script stops on any failure):
  K1 sigma 0.25 margins at vx 0.1 to 0.5 are within +-0.013 at three decimals (D14: "within +-0.013 per step")
  K2 the fine-kernel margins equal D14's six sigma_f = 0.01 numbers (+0.401 / +0.233 / +0.098 / +0.026 / +0.205 / +0.426)
     at three decimals, rounded up (D14's rounding; rounding to nearest disagrees by 0.001 at 0.2, 0.3 and 0.5 m/s)
  K3 E3 points outside the band: C at -0.4, -0.2, 0.2, 0.4; D at -0.2, 0.2 only (REPORT steps 8 and 9, D15)
  K4 every summary read has B4_terrain_version == 2 (slope foot moves with the seed) and five distinct +15 deg slope
     rollouts for C and D; corrected battery B5 (friction 0.25 / 0.5 / 1.0 on the B1 course, set on the feet since 15 Dec) in the final
     summaries of A3, B, C and D: B5_friction_set_on == "feet", no fall, every mu differs from B1 (nominal 0.8), and
     C at mu 0.25 has first segment errors 0.002, 0.013, 0.016, 0.012 m/s (the coordinator's quoted values); writes
     the mean segment error per mu to failures_checks.json for the page's table.
     (The first B5 version edited the floor; its summaries were identical to B1 in every segment. They were replaced by
     the re-run, so that state is no longer checkable from the summaries; K5 reproduces its cause.)
  K5 why the first B5 was inert, on the repository model in CPU MuJoCo (known answer: MuJoCo documentation, modeling.html, Contact
     parameters: the higher-priority geom's friction is used): foot geoms priority 1, floor 0; with the floor set to 0.25
     and to 1.0 every foot-floor contact reports mu 0.8; control: feet set to 0.25 -> contacts report 0.25; a 2 s
     rollout of runs/C/final.npz (battery.rollout, B1 course) with B5's floor edit is bitwise equal to the unmodified
     model, and the foot edit differs

usage: .venv-eval/bin/python site/figscripts/failures.py"""
import json, math, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dynamics'))
import style  # noqa: E402  (sets the shared rcParams)
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / 'figures' / 'site'
SM = ROOT / 'smoke'
P = 'diag_step4_reward_landscape_energy-0.0002_feet_clearance-0.5'
FINE = '_tracking_lin_vel_fine1.0_tracking_ang_vel_fine0.5'
# command label -> (suffix of the undershoot file, suffix added for the gait-fixed exact-tracking file)
PAIRS = {'vx 0.1': ('_cmd0.1_0_0', '_pcmd0.166_0_0'), 'vx 0.2': ('_cmd0.2_0_0', '_pcmd0.245_0_0'),
         'vx 0.3': ('_cmd0.3_0_0', '_pcmd0.329_0_0'), 'vx 0.5': ('', '_pcmd0.52_0_0'),
         'vx -0.3': ('_cmd-0.3_0_0', '_pcmd-0.345_0_0'), 'vy 0.25': ('_cmd0_0.25_0', '_pcmd0_0.3_0')}
D14_FINE_002 = [0.240, 0.128, 0.050, 0.011, 0.108, 0.255]      # DECISIONS D14, sigma_f 0.02
D14_FINE_001 = [0.401, 0.233, 0.098, 0.026, 0.205, 0.426]      # DECISIONS D14, sigma_f 0.01


def S(name):
    return json.loads((SM / f'{name}.json').read_text())['S']['total_scaled_per_step']


def margins(variant):
    out = {}
    for lab, (a, b) in PAIRS.items():
        if variant == 'fine':
            f0, f1 = P + FINE + a, P + FINE + a + b
        else:
            f0, f1 = P + a + variant, P + a + variant + b
        if (SM / f'{f0}.json').exists() and (SM / f'{f1}.json').exists():
            out[lab] = S(f1) - S(f0)
    return out


def check_b5_cause():
    import numpy as np
    import mujoco
    import battery as B, go2_model
    feet = ('FL', 'FR', 'RL', 'RR')

    def contact_mu(m):
        d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
        for _ in range(200):
            mujoco.mj_step(m, d)
        fl = m.geom('floor').id; fg = {m.geom(f).id for f in feet}
        return sorted({round(float(d.contact[i].friction[0]), 6) for i in range(d.ncon)
                       if {d.contact[i].geom1, d.contact[i].geom2} & fg and fl in (d.contact[i].geom1, d.contact[i].geom2)})

    m0 = go2_model.model('repo')
    pri = (int(m0.geom_priority[m0.geom('floor').id]), [int(m0.geom_priority[m0.geom(f).id]) for f in feet])
    floor_edit = {}
    for mu in (0.25, 1.0):
        m = go2_model.model('repo'); m.geom_friction[m.geom('floor').id, 0] = mu; floor_edit[str(mu)] = contact_mu(m)
    mf = go2_model.model('repo')
    for f in feet:
        mf.geom_friction[mf.geom(f).id, 0] = 0.25
    foot_edit = contact_mu(mf)
    pi = B.Policy(str(ROOT / 'runs/C/final.npz')); fn, _ = B.sched_fn(B.COURSE)
    r0 = B.rollout(go2_model.model('repo'), pi, fn, 2.0)
    mb = go2_model.model('repo'); mb.geom_friction[mb.geom('floor').id, 0] = 0.25
    d_floor = float(np.abs(B.rollout(mb, pi, fn, 2.0)['q'] - r0['q']).max())
    d_foot = float(np.abs(B.rollout(mf, pi, fn, 2.0)['q'] - r0['q']).max())
    out = dict(priority_floor=pri[0], priority_feet=pri[1], contact_mu_floor_edit=floor_edit, contact_mu_foot_edit=foot_edit,
               rollout_max_dq_floor_edit=d_floor, rollout_max_dq_foot_edit=d_foot)
    ok = (pri[0] == 0 and pri[1] == [1, 1, 1, 1] and all(v == [0.8] for v in floor_edit.values()) and foot_edit == [0.25]
          and d_floor == 0.0 and d_foot > 0.0)
    return ok, out


def main():
    OUT.mkdir(parents=True, exist_ok=True); rep = {}
    m25, m10, mf = margins(''), margins('_sigma0.1'), margins('fine')
    rep['margin_sigma0.25'], rep['margin_sigma0.1'], rep['margin_fine0.01'] = m25, m10, mf
    k1 = all(round(abs(m25[k]), 3) <= 0.013 for k in ('vx 0.1', 'vx 0.2', 'vx 0.3', 'vx 0.5'))
    k2 = [math.ceil(round(mf[k], 6) * 1000) / 1000 for k in PAIRS] == D14_FINE_001
    print('K1', k1, {k: round(v, 4) for k, v in m25.items()}); print('K2', k2, {k: round(v, 4) for k, v in mf.items()})

    out_band = {}
    for r in ('A3', 'B', 'C', 'D'):
        rows = json.loads((ROOT / 'runs' / r / 'extend.json').read_text())['E3']['rows']
        out_band[r] = [(row['cmd'][2], abs(row['wz'] - row['cmd'][2]), max(0.05, 0.2 * abs(row['cmd'][2])), row['fallen'])
                       for row in rows]
    outs = {r: sorted(round(c, 1) for c, e, t, _ in v if e > t) for r, v in out_band.items()}
    rep['E3_outside_band'] = outs
    k3 = outs['C'] == [-0.4, -0.2, 0.2, 0.4] and outs['D'] == [-0.2, 0.2]
    print('K3', k3, outs)

    k4 = True; rep['B5_mean_seg_err'] = {}
    for r in ('A3', 'B', 'C', 'D'):
        s = json.loads((ROOT / 'runs' / r / 'battery' / 'ckpt_00206438400' / 'summary.json').read_text())
        b1 = [seg['track'] for seg in s['B1']['segments']]
        k4 &= s.get('B5_friction_set_on') == 'feet' and len(s['B5']) == 3 and s.get('B4_terrain_version') == 2
        mean = lambda segs: round(sum(t['exy'] for t in segs) / len(segs), 4)  # noqa: E731
        rep['B5_mean_seg_err'][r] = {'0.8 (B1)': mean(b1)}
        for x in s['B5']:
            k4 &= x['fell_t'] is None and x['segments'] != b1
            rep['B5_mean_seg_err'][r][str(x['mu'])] = mean(x['segments'])
        if r in ('C', 'D'):                  # slope rows on the page: B4 x at +15 deg, foot of the slope 0.5 + 0.075 seed
            sl = sorted((x['seed'], x['x'], x['fell_t']) for x in s['B4'] if x['kind'] == 'slope' and x['level'] == 15)
            rep[f'{r}_slope15'] = dict(x=[round(x, 3) for _, x, _ in sl], past_foot=[round(x - (0.5 + 0.075 * sd), 3) for sd, x, _ in sl],
                                       falls=sum(f is not None for *_, f in sl))
            k4 &= len({round(x, 6) for _, x, _ in sl}) == 5          # version 2: five distinct slope rollouts
        if r == 'C':
            first = [round(t['exy'], 3) for t in s['B5'][0]['segments'][:4]]
            k4 &= s['B5'][0]['mu'] == 0.25 and first == [0.002, 0.013, 0.016, 0.012]
            rep['C_B5_mu0.25_first4'] = first; rep['C_B1_first4'] = [round(t['exy'], 3) for t in b1[:4]]
    print('K4', k4, rep['B5_mean_seg_err'])
    k5, rep['B5_cause'] = check_b5_cause()
    print('K5', k5, rep['B5_cause'])
    if not (k1 and k2 and k3 and k4 and k5):
        sys.exit('a check failed; no figure written')

    # failures_margin
    labs = list(PAIRS); xi = {k: i for i, k in enumerate(labs)}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axhline(0.02, color=style.INK2, lw=0.9, ls='--')
    ax.text(len(labs) - 0.55, 0.02, 'selection threshold +0.02', va='bottom', ha='right', fontsize=8, color=style.INK2)
    ax.axhline(0.0, color=style.INK, lw=0.8)
    ser = [('σ = 0.25 (A3, B)', m25, style.RUN_COLOR['A3'], 'o', '-'),
           ('σ = 0.1 (not trained)', m10, '#666666', 's', '-'),
           ('σ_f = 0.02 added (not trained; D14 values)', dict(zip(labs, D14_FINE_002)), style.SERIES[6], '^', ':'),
           ('σ_f = 0.01 added (C, D)', mf, style.RUN_COLOR['C'], 'D', '-')]
    for lab, d, c, mk, ls in ser:
        ks = [k for k in labs if k in d]
        ax.plot([xi[k] for k in ks], [d[k] for k in ks], marker=mk, ms=4.5, color=c, ls=ls, label=lab)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels([l.replace('vx ', 'vx ').replace('vy ', 'vy ') + ' m/s' for l in labs])
    ax.set_ylabel('exact tracking − undershoot\n(reward per 20 ms step)'); ax.set_xlabel('target command, A3 gait held fixed')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_title('Gait-fixed reward margin of exact tracking over A3\'s undershoot')
    for ext in ('svg', 'png'):
        fig.savefig(OUT / f'failures_margin.{ext}')
    plt.close(fig)

    # failures_yaw
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    cs = [c for c, *_ in out_band['C']]
    ax.fill_between(cs, 0, [max(0.05, 0.2 * abs(c)) for c in cs], color=style.GRID, alpha=0.9, lw=0, label='registered band')
    for r in ('A3', 'B', 'C', 'D'):
        v = out_band[r]
        ax.plot([c for c, *_ in v], [e for _, e, *_ in v], marker='o', ms=3.5, color=style.RUN_COLOR[r], label=f'run {r}')
    ax.set_xlabel('commanded yaw rate, turning in place (rad/s)'); ax.set_ylabel('|measured − commanded| (rad/s)')
    ax.set_title('Turning in place: steady yaw-rate error against the C-D / D-D band')
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=8)
    for ext in ('svg', 'png'):
        fig.savefig(OUT / f'failures_yaw.{ext}')
    plt.close(fig)
    (OUT / 'failures_checks.json').write_text(json.dumps(rep, indent=1))
    print('wrote', OUT / 'failures_margin.svg', OUT / 'failures_yaw.svg')


if __name__ == '__main__':
    main()
