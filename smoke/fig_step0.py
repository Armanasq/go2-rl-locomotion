"""Step 0 figure: measured policy steps per second (20 ms of simulated time each) by stack, model and batch size."""
import json, pathlib, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from paths import MODULES; sys.path.insert(0, str(MODULES)); import figstyle as fs  # noqa: E402

full = json.loads((HERE / 'step0_throughput.json').read_text())
fresh = [json.loads(l) for l in (HERE / 'step0_throughput_fresh.jsonl').read_text().splitlines()]
wr = json.loads((HERE / 'step0_throughput_warp_repo_noprealloc.json').read_text())
fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[2, 1]))
sty = {('mjx-jax', 'train'): dict(color=fs.C['est2'], marker='o'), ('mjx-warp', 'train'): dict(color=fs.C['est'], marker='s'),
       ('mjx-warp', 'repo'): dict(color=fs.C['plan'], marker='D')}
for key, st in sty.items():
    pts = sorted((r['n'], r['policy_sps']) for r in full if (r['stack'], r['variant']) == key and 'policy_sps' in r)
    if pts:
        ax[0].plot(*zip(*pts), ls='--', alpha=0.6, label=f'{key[0]} {key[1]} (one process, all runs)', **st)
    pf = sorted((r['n'], r['policy_sps']) for r in fresh + wr if (r['stack'], r['variant']) == key and 'policy_sps' in r)
    if pf:
        ax[0].plot(*zip(*pf), ls='none', ms=9, mfc='white', label=f'{key[0]} {key[1]} (fresh process)', **st)
for r in full + wr:
    if 'error' in r:
        ax[0].plot(r['n'], 2e3, marker='x', color=fs.C['bad'], ms=9)
        ax[0].annotate(f"{r['stack']} {r['variant']} n={r['n']}: {r['error'].split(':')[0]}", (r['n'], 2e3), fontsize=6,
                       rotation=30, color=fs.C['bad'])
ax[0].set_xscale('log', base=2); ax[0].set_yscale('log'); ax[0].set_xlabel('parallel environments')
ax[0].set_ylabel('policy steps / s (20 ms each)'); ax[0].legend(fontsize=6.5, loc='upper left'); ax[0].set_title('GPU1, MJX')
cpu = [r for r in full if r['stack'] == 'cpu-mujoco']
for v, c in (('repo', fs.C['plan']), ('train', fs.C['est'])):
    pts = sorted((r['n'], r['policy_sps']) for r in cpu if r['variant'] == v)
    ax[1].plot(*zip(*pts), marker='o', color=c, label=f'CPU MuJoCo, {v}')
ax[1].set_xlabel('processes (24 cores, shared: load average 22 to 32)'); ax[1].set_ylabel('policy steps / s')
ax[1].legend(fontsize=7); ax[1].set_title('CPU MuJoCo (C library)')
fs.save(fig, HERE.parent / 'figures/step0_throughput')
print('ok')
