"""Figures and checked numbers for site/pages/experiments.html.

Run in .venv-eval from the repository root, CPU only:
    CUDA_VISIBLE_DEVICES= .venv-eval/bin/python site/figscripts/experiments.py [--smoke]
--smoke runs only the checks below and prints the numbers; without it the two figures are written as well:
    figures/site/experiments_speed_error.{svg,png}   eval speed error per step against env steps, every training run
    figures/site/experiments_gpu_ledger.{svg,png}    cumulative GPU-hours against machine time, with the budget in force

Smoke checks. The pass criteria were written before the first run; the known answers come from files written at the time
by other code or by hand (DECISIONS.md, PREREG.sha256), or from hand arithmetic:
  S1 A3's eval speed error per step (episode sum / episode length) at 0, 22.9, 45.9, 68.8 and 91.75 M steps rounds to
     0.807, 0.193, 0.103, 0.096, 0.087 m/s (DECISIONS D10 outcome)
  S2 run A at 103.2 M rounds to 0.810 m/s (D8 outcome); A2 at 91.75 M rounds to 0.744 m/s (D9 outcome)
  S3 eval spacing: A every 7 x 163 840 x 10 = 11 468 800 steps, every other run 14 x 163 840 x 10 = 22 937 600 (hand, D8)
  S4 eval rows: A 10 (0 to 103.2 M), A2 5 (0 to 91.75 M), B1 to B3 6 (0 to 114.7 M, D11), A3 B C D 10 (to 206.4 M)
  S5 GPU ledger: the rows up to and including run Cd sum to Cd's recorded cumulative 5.86 within 0.01 (hand sum 5.857 on
     15 Dec), and all rows sum to the last cumulative value within 0.02 (each running total is rounded to 0.01)
  S6 machine 05:55:15 + 0:48:21 = real 06:43:36 (PREREG.sha256 line 2)
  S7 sha256(PREREG.md) equals the last PREREG.md hash in PREREG.sha256 (addendum 5)
  S8 no warning of any kind while loading data or drawing (warnings are findings)
"""
import datetime as dt
import hashlib
import json
import pathlib
import re
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dynamics'))
warnings.simplefilter('always')
caught = []
warnings.showwarning = lambda m, c, f, l, *a, **k: caught.append(f'{c.__name__}: {m} ({f}:{l})')

import style  # noqa: E402  (palette, fonts, rcParams)
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / 'figures' / 'site'
RUNS = ['A', 'A2', 'A3', 'B', 'B1', 'B2', 'B3', 'C', 'D']
SKEW = dt.timedelta(minutes=48, seconds=21)


def evals(run):
    with open(ROOT / 'runs' / run / 'progress.jsonl') as f:
        rows = [json.loads(l) for l in f]
    ev = [r for r in rows if 'eval/episode_reward' in r]
    return [(r['step'], r['eval/episode_vel_err_xy'] / r['eval/avg_episode_length'],
             r['eval/episode_yaw_err'] / r['eval/avg_episode_length'], r['wall_s']) for r in ev]


def ledger():
    """Rows of the PREREG-budget table of GPU_LEDGER.md: (label, end time as hh:mm[:ss], GPU-h, cumulative)."""
    txt = (ROOT / 'GPU_LEDGER.md').read_text().split('## PREREG budget')[1]
    rows = []
    for line in txt.splitlines():
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) >= 4 and re.fullmatch(r'[0-9.]+', c[2] or '-') and re.fullmatch(r'[0-9.]+', c[3] or '-'):
            end = re.findall(r'(\d\d:\d\d(?::\d\d)?)', c[1])[-1]
            rows.append((c[0], end, float(c[2]), float(c[3])))
    return rows


def hours(hms):
    p = [int(x) for x in hms.split(':')] + [0]
    return p[0] + p[1] / 60 + p[2] / 3600


def checks():
    ok, out = True, {}
    E = {r: evals(r) for r in RUNS}

    def chk(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f'{name}: {"PASS" if cond else "FAIL"}  {detail}')

    a3 = [round(e[1], 3) for e in E['A3'][:5]]
    chk('S1', a3 == [0.807, 0.193, 0.103, 0.096, 0.087], f'A3 {a3}')
    a = [e for e in E['A'] if e[0] == 103219200][0][1]; a2 = [e for e in E['A2'] if e[0] == 91750400][0][1]
    chk('S2', round(a, 3) == 0.810 and round(a2, 3) == 0.744, f'A {a:.4f} A2 {a2:.4f}')
    sp = {r: sorted({E[r][i + 1][0] - E[r][i][0] for i in range(len(E[r]) - 1)}) for r in RUNS}
    chk('S3', sp['A'] == [11468800] and all(sp[r] == [22937600] for r in RUNS if r != 'A'), f'{sp}')
    n = {r: len(E[r]) for r in RUNS}
    want = dict(A=10, A2=5, A3=10, B=10, B1=6, B2=6, B3=6, C=10, D=10)
    last = {r: E[r][-1][0] for r in RUNS}
    chk('S4', n == want and last['B1'] == last['B2'] == last['B3'] == 114688000, f'{n} last {last}')
    L = ledger()
    s = sum(x[2] for x in L)
    icd = next(i for i, r in enumerate(L) if r[0].startswith('Cd (C rerun'))
    scd = sum(r[2] for r in L[:icd + 1])
    chk('S5', abs(scd - 5.86) <= 0.01 and L[icd][3] == 5.86 and abs(s - L[-1][3]) <= 0.02,
        f'{len(L)} rows, to Cd {scd:.3f} (recorded {L[icd][3]}), all {s:.3f}, last cumulative {L[-1][3]}')
    real = (dt.datetime(2026, 12, 15, 5, 55, 15) + SKEW).strftime('%H:%M:%S')
    chk('S6', real == '06:43:36', real)
    h = hashlib.sha256((ROOT / 'PREREG.md').read_bytes()).hexdigest()
    last_reg = [l.split()[0] for l in (ROOT / 'PREREG.sha256').read_text().splitlines() if l.endswith('PREREG.md')][-1]
    chk('S7', h == last_reg, h)
    out['evals'] = {r: [(e[0], round(e[1], 4), round(e[2], 4)) for e in E[r]] for r in RUNS}
    out['wall_min'] = {r: round(E[r][-1][3] / 60, 1) for r in RUNS}
    out['ledger_sum'] = round(s, 3)
    tp = {}
    for r in RUNS:     # throughput from the first evaluation after initialisation to the last log record, evals included
        with open(ROOT / 'runs' / r / 'progress.jsonl') as f:
            last = [json.loads(l) for l in f][-1]
        tp[r] = round((last['step'] - E[r][1][0]) / (last['wall_s'] - E[r][1][3]))
    out['steps_per_s_after_first_eval'] = tp
    out['addenda_real'] = {t: (dt.datetime(2026, 12, 15, *map(int, t.split(':'))) + SKEW).strftime('%H:%M:%S')
                           for t in ['05:55:15', '07:55:41', '08:34:11', '11:44:25', '12:31:47', '13:43:05']}
    return ok, out, E, L


def fig_speed(E):
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for r in RUNS:
        x = [e[0] / 1e6 for e in E[r]]; y = [e[1] for e in E[r]]
        ax.plot(x, y, color=style.RUN_COLOR[r], marker='o', ms=3.2, label=r,
                ls='--' if r in ('B1', 'B2', 'B3') else '-')
    ax.axhline(0.5, color=style.INK2, lw=0.8, ls=':')
    ax.text(207, 0.515, 'stopping rule of D8, D9, D10: 0.5 m/s near half the run', ha='right', va='bottom',
            fontsize=8, color=style.INK2)
    ax.set_xlabel('environment steps (M)')
    ax.set_ylabel('eval speed error per step (m/s)')
    ax.set_title('Training evaluation: speed error per 20 ms step, 128 envs, deterministic policy')
    ax.set_xlim(-4, 212); ax.set_ylim(0, 0.9)
    ax.legend(ncol=1, loc='center left', bbox_to_anchor=(1.01, 0.5))
    return fig


def fig_ledger(L):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    pts = sorted((hours(e), g, lab) for lab, e, g, _ in L)
    t0 = hours('05:55:15')
    xs, ys, c = [t0], [0.0], 0.0
    for t, g, _ in pts:
        c += g; xs.append(t); ys.append(c)
    ax.step(xs, ys, where='post', color=style.SERIES[0], lw=2, label='GPU-h used (sum of ledger rows by end time)')
    budget = [('05:55:15', 3.0, 'PREREG 3.0'), ('07:19', 4.5, 'D11 4.5'), ('11:32', 5.3, 'D14 5.3'),
              ('13:43', 6.5, 'D16 6.5'), ('14:21', 12.5, 'D17 12.5'), ('15:46', 18.5, 'D21 18.5')]
    tend = max(xs) + 0.25
    bx = [hours(b[0]) for b in budget] + [tend]
    by = [b[1] for b in budget] + [budget[-1][1]]
    ax.step(bx, by, where='post', color=style.INK2, lw=1.2, ls='--', label='budget in force (recorded before spending)')
    for t, v, lab in budget:
        right = lab.startswith(('D16', 'D17', 'D21'))
        ax.text(hours(t) + (-0.04 if right else 0.04), v + 0.15, lab, fontsize=8, color=style.INK2, va='bottom',
                ha='right' if right else 'left')
    for t, g, lab in pts:
        m = re.match(r'(Cd|A3|B|C|D|A2|A|N_s0|C_s1|NH_s0) \(|B1, B2, B3', lab)
        if m:
            name = 'B1-B3' if lab.startswith('B1') else m.group(1)
            y = ys[xs.index(t)]
            off, ha = ((4, -13), 'left') if name in ('D', 'Cd', 'NH_s0') else ((-3, 4), 'right')
            ax.annotate(name, (t, y), xytext=off, textcoords='offset points', ha=ha, fontsize=8, color=style.INK)
    ticks = list(range(6, int(tend) + 1))
    ax.set_xticks(ticks); ax.set_xticklabels([f'{h:02d}:00' for h in ticks])
    ax.set_xlim(5.75, tend); ax.set_ylim(0, 20)
    ax.set_xlabel('machine clock, 15 Dec 2026 (real UTC = machine + 0:48:21)')
    ax.set_ylabel('GPU-hours on GPU1')
    ax.set_title('GPU ledger against the budget (pre-registration smoke work, 0.57 GPU-h or less, not counted)')
    ax.legend(loc='upper left')
    return fig


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('svg', 'png'):
        fig.savefig(OUT / f'experiments_{name}.{ext}')
    plt.close(fig)
    print('wrote', OUT / f'experiments_{name}.svg')


if __name__ == '__main__':
    ok, out, E, L = checks()
    print(json.dumps({k: v for k, v in out.items() if k != 'evals'}, indent=1))
    print(json.dumps(out['evals']))
    if '--smoke' not in sys.argv:
        save(fig_speed(E), 'speed_error')
        save(fig_ledger(L), 'gpu_ledger')
    print('S8:', 'PASS' if not caught else 'FAIL', caught)
    ok &= not caught
    print('SMOKE', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)
