"""Step 5 comparison on identical commands: PPO runs (this module's results.json, measured by validate.py) against module 09,
DAgger, BC, module 10 MPC, CEM and ES (module 16's results.json, same harness, same commands, same start).
Writes figures/step5_compare.png|svg and smoke/step5_compare.md (the table pasted in the report).
usage: python smoke/fig_step5_compare.py [run ...]"""
import json, pathlib, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent; MOD = HERE.parent
sys.path.insert(0, str(MOD)); from paths import MODULES; sys.path.insert(0, str(MODULES)); import figstyle as fs  # noqa: E402

r16 = json.loads((MODULES / 'm16_learning' / 'results.json').read_text())
r = json.loads((MOD / 'results.json').read_text())
runs = sys.argv[1:] or list(r['runs'])
cmds = [tuple(c) for c in r16['eval_cmds']]
rows = {f'PPO {n} (this module)': r['runs'][n]['fixed'] for n in runs}
for k, lab in (('m09_eval', 'module 09 (expert)'), ('m10_eval', 'module 10 MPC'), ('bc_eval', 'BC (module 16)'),
               ('dagger_eval', 'DAgger (module 16)'), ('cem_eval', 'module 09 + CEM gait (module 16)'),
               ('es_eval', 'DAgger + ES (module 16)')):
    if k in r16:
        rows[lab] = r16[k]
sweep = {f'PPO {n} (this module)': r['runs'][n]['sweep_falls'] for n in runs}
for k, lab in (('m09', 'module 09 (expert)'), ('m09_cem', 'module 09 + CEM gait (module 16)'), ('dagger', 'DAgger (module 16)'),
               ('dagger_es', 'DAgger + ES (module 16)')):
    if k in r16.get('sweep_falls', {}):
        sweep[lab] = r16['sweep_falls'][k]

md = ['| Controller | Falls (10 cmds) | Mean speed error (m/s) | Max speed error (m/s) | Max yaw-rate error (rad/s) | Sweep falls (21) |',
      '|---|---|---|---|---|---|']
for lab, x in rows.items():
    f4 = lambda v: 'n/a (falls)' if v is None else f'{v:.4f}'
    md.append(f"| {lab} | {x['falls']} | {f4(x['exy_mean'])} | {f4(x['exy_max'])} | {f4(x['ewz_max'])} | {sweep.get(lab, '')} |")
md.append(''); md.append('Per command, speed error (m/s) / yaw-rate error (rad/s), last 2 s of 4 s:'); md.append('')
md.append('| Command (vx, vy, wz) | ' + ' | '.join(rows) + ' |'); md.append('|---|' + '---|' * len(rows))
for i, c in enumerate(cmds):
    md.append(f'| {c} | ' + ' | '.join(('fell' if x['rows'][i][0] or x['rows'][i][1] is None else f"{x['rows'][i][1]:.3f} / {x['rows'][i][2]:.3f}")
                                       for x in rows.values()) + ' |')
(HERE / 'step5_compare.md').write_text('\n'.join(md) + '\n'); print('\n'.join(md))

fig, ax = plt.subplots(figsize=(11, 4))
labs = list(rows); w = 0.8 / len(labs)
cols = [fs.C['est'], fs.C['est2'], fs.C['plan'], fs.C['gt'], fs.C['good'], fs.C['bad'], '#8c564b', '#e377c2', '#17becf']
for j, lab in enumerate(labs):
    e = [np.nan if (x[0] or x[1] is None) else x[1] for x in rows[lab]['rows']]
    ax.bar(np.arange(len(cmds)) + (j - len(labs) / 2) * w + w / 2, e, w, label=lab, color=cols[j % len(cols)])
ax.axhline(0.033, color=fs.C['bad'], lw=0.8, ls='--'); ax.text(len(cmds) - 0.5, 0.034, 'PREREG P2 (mean) 0.033', fontsize=7, ha='right')
ax.set_yscale('log'); ax.set_xticks(range(len(cmds)), [str(c) for c in cmds], rotation=30, fontsize=7)
ax.set_ylabel('speed error (m/s), last 2 s'); ax.legend(fontsize=6.5, ncol=3)
ax.set_title('The 10 fixed commands, identical harness: PPO against module 09, 10 and 16 controllers')
fs.save(fig, MOD / 'figures' / 'step5_compare')
