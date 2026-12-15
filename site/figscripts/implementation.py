"""Figure for site/pages/implementation.html.

implementation_warp_graphs: the number of CUDA graphs held by Warp's busiest FFI callable (train.py's memory accounting,
field mem/warp_graphs_max_per_callable of runs/<run>/progress.jsonl) against environment steps, for the two diagnosis runs
of DECISIONS D7: A_memdiag2 (MJX's default GraphMode.WARP, no cap; died at its last record) and A_cap2_diag (the same
configuration with train.py --graph_cache_max 2). One axis, step lines, the crash marked.

Known answers (--smoke checks them before drawing; the figure is not written if one fails):
  K1  one training record per training step: consecutive training records (evaluation records are separate lines with
      the same step, found when K1 first failed on A_cap2_diag's eval at 11 468 800) differ by num_envs x unroll_length
      = 8192 x 20 = 163 840 steps (hand product of runs/<run>/config.json args.num_envs and ppo.unroll_length)
  K2  A_memdiag2's last record is 6 881 280 = 6 x 7 x 163 840 steps (hand; DECISIONS D7 and the crash in
      runs_A_memdiag2.log, which ends "Failed to allocate 9437184 bytes")
  K3  in A_memdiag2 the count rises by one at steps exactly 7 x 163 840 = 1 146 880 apart (one brax epoch, D7)
  K4  A_cap2_diag never holds more than 2 graphs, and runs past 6 881 280 steps

usage: .venv-eval/bin/python site/figscripts/implementation.py [--smoke]"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dynamics'))
import style  # noqa: E402  (sets the shared rcParams)
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / 'figures' / 'site'
KEY = 'mem/warp_graphs_max_per_callable'


def load(run):
    with open(ROOT / 'runs' / run / 'progress.jsonl') as f:
        rows = [json.loads(l) for l in f]
    cfg = json.loads((ROOT / 'runs' / run / 'config.json').read_text())
    return [(r['step'], r[KEY]) for r in rows if KEY in r and 'eval/episode_reward' not in r], cfg


def checks():
    u, cu = load('A_memdiag2'); c, cc = load('A_cap2_diag'); res = {}
    batch = cu['args']['num_envs'] * cu['ppo']['unroll_length']
    res['K1'] = batch == 163840 and all(b[0] - a[0] == batch for s in (u, c) for a, b in zip(s, s[1:]))
    res['K2'] = u[-1][0] == 6 * 7 * 163840 == 6881280 and 'Failed to allocate 9437184 bytes' in (
        ROOT / 'runs_A_memdiag2.log').read_text()
    rises = [b[0] for a, b in zip(u, u[1:]) if b[1] > a[1]]
    res['K3'] = len(rises) >= 2 and all(y - x == 7 * 163840 for x, y in zip(rises, rises[1:]))
    res['K4'] = max(g for _, g in c) == 2 and c[-1][0] > 6881280
    res['rises'] = rises; res['counts'] = sorted({g for _, g in u}); res['cap_last_step'] = c[-1][0]
    return res, u, c


def main():
    res, u, c = checks()
    print(json.dumps(res))
    ok = all(res[k] for k in ('K1', 'K2', 'K3', 'K4'))
    print('SMOKE', 'PASS' if ok else 'FAIL')
    if not ok or '--smoke' in sys.argv:
        return 0 if ok else 1
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.step([s / 1e6 for s, _ in u], [g for _, g in u], where='post', color=style.SERIES[1], lw=2,
            label='A_memdiag2: MJX default (Warp keeps up to 32 graphs)')
    ax.step([s / 1e6 for s, _ in c], [g for _, g in c], where='post', color=style.SERIES[0], lw=2,
            label='A_cap2_diag: train.py --graph_cache_max 2')
    ax.plot([u[-1][0] / 1e6], [u[-1][1]], 'x', color=style.SERIES[7], ms=9, mew=2)
    ax.annotate('out of memory capturing\nthe 7th graph, 6 881 280 steps', (u[-1][0] / 1e6, u[-1][1]),
                xytext=(7.4, 5.2), fontsize=8, color=style.INK2, arrowprops=dict(arrowstyle='-', color=style.INK2, lw=0.6))
    ax.set_xlabel('environment steps (millions)'); ax.set_ylabel('CUDA graphs, busiest callable')
    ax.set_ylim(0, 7.5); ax.set_xlim(0, max(c[-1][0], u[-1][0]) / 1e6 * 1.02)
    ax.legend(loc='upper left')
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'implementation_warp_graphs.{ext}')
    plt.close(fig)
    print('wrote', OUT / 'implementation_warp_graphs.svg')
    return 0


if __name__ == '__main__':
    sys.exit(main())
