"""DR ablation at matched training (PREREG addendum 2): the 114 688 000-step checkpoint of each run, on CPU MuJoCo through
module 16's harness. Known answers checked first: module 09 at (0.5, 0, 0) equals module 16's fixed-command error, and the
model's total mass after +2 kg on the base equals the unmodified total + 2 (mj_getTotalmass).
usage: .venv-eval/bin/python ablate.py A3 B B1 B2 B3
       .venv-eval/bin/python ablate.py --smoke A3     (one run, 2 impulses, 1 mass: end to end in ~1 min)"""
import json, os, pathlib, subprocess, sys
import numpy as np
import mujoco
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as EV  # noqa: E402
V16, sim = EV.V16, EV.sim
from paths import MODULES, RL_PYTHON  # noqa: E402
sys.path.insert(0, str(MODULES)); import figstyle as fs  # noqa: E402
STEP = 114688000
RL_PY = RL_PYTHON
MASS_CMDS = [(0.5, 0.0, 0.0), (0.0, 0.25, 0.0), (0.0, 0.0, 0.8)]


def npz_for(run):
    pkl = HERE / 'runs' / run / f'ckpt_{STEP:011d}.pkl'; npz = pkl.with_suffix('.npz')
    if not npz.exists():   # unpickling imports JAX: CPU only, in the training venv
        subprocess.run([str(RL_PY), '-c', f'import sys; sys.path.insert(0, {str(HERE)!r}); import policy_np; '
                        f'policy_np.export({str(pkl)!r}, {str(npz)!r})'], check=True,
                       env=os.environ | dict(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES=''))
    return npz


def push_threshold(rows):
    """largest impulse I such that no push of magnitude <= I (either direction) fell"""
    thr = 0.0
    for I in sorted({abs(r['impulse_Ns']) for r in rows}):
        if any(r['fallen'] for r in rows if abs(r['impulse_Ns']) == I):
            break
        thr = I
    return thr


def main():
    smoke = '--smoke' in sys.argv; runs = [a for a in sys.argv[1:] if not a.startswith('--')]
    m, d = sim.load(); base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'base'); assert base > 0
    r16 = json.loads((MODULES / 'm16_learning' / 'results.json').read_text())
    ka = V16.summarise(V16.evaluate(m, d, dict(type='expert'), [(0.5, 0.0, 0.0)]))['rows'][0][1]
    ka_ref = r16['m09_eval']['rows'][2][1]
    M0 = mujoco.mj_getTotalmass(m); m.body_mass[base] += 2.0; M2 = mujoco.mj_getTotalmass(m); m.body_mass[base] -= 2.0
    known = dict(m09_05=dict(measured=ka, module16=ka_ref, pass_=bool(abs(ka - ka_ref) < 1e-6)),
                 mass=dict(M0=M0, M_plus2=M2, pass_=bool(abs(M2 - M0 - 2.0) < 1e-9 and abs(mujoco.mj_getTotalmass(m) - M0) < 1e-12)))
    print('known answers', known, flush=True)
    if not all(v['pass_'] for v in known.values()):
        sys.exit('known answer FAIL: stopping')
    impulses = (10.0, 30.0) if smoke else tuple(float(x) for x in range(10, 61, 5))
    masses = (2.0,) if smoke else (2.0, -1.0, 4.0)
    out = dict(step=STEP, known_answers=known, runs={})
    for run in runs:
        npz = npz_for(run); spec = EV.spec_for(npz, d); R = {}
        if not smoke:
            fx = V16.summarise(V16.evaluate(m, d, spec, V16.EVAL_CMDS))
            R['fixed'] = dict(falls=fx['falls'], exy_mean=fx['exy_mean'])
            sw = {str(f): V16.summarise(V16.evaluate(m, d, spec, V16.SW_CMDS, mu=f, dur=V16.SW_DUR, win=V16.SW_WIN))
                  for f in V16.MUS}
            R['sweep'] = {k: dict(falls=v['falls'], exy_mean=v['exy_mean']) for k, v in sw.items()}
            R['sweep_falls'] = int(sum(v['falls'] for v in sw.values()))
        pr = EV.push_test(m, d, npz, impulses=impulses)
        R['pushes'] = [(p['impulse_Ns'], p['fallen']) for p in pr]; R['push_threshold_Ns'] = push_threshold(pr)
        R['mass'] = {}
        for dm in masses:
            m.body_mass[base] += dm
            try:
                s = V16.summarise(V16.evaluate(m, d, spec, MASS_CMDS))
            finally:
                m.body_mass[base] -= dm
            R['mass'][f'{dm:+g}'] = dict(falls=s['falls'], exy_mean=s['exy_mean'])
        assert abs(mujoco.mj_getTotalmass(m) - M0) < 1e-12
        out['runs'][run] = R
        print(run, {k: v for k, v in R.items() if k not in ('sweep', 'pushes')}, flush=True)
    dst = HERE / ('smoke/ablate_smoke.json' if smoke else 'ablation.json')
    dst.write_text(json.dumps(out, indent=1, default=float)); print('wrote', dst)
    if smoke:
        return
    names = list(out['runs']); x = np.arange(len(names))
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    ax[0].bar(x, [out['runs'][n]['fixed']['exy_mean'] for n in names], color=fs.C['est'])
    ax[0].axhline(0.033, color=fs.C['bad'], ls='--', lw=1, label='P2 threshold'); ax[0].legend(fontsize=7)
    ax[0].set_title('fixed commands: mean speed error (m/s)')
    for n in names:
        mus = [float(k) for k in out['runs'][n]['sweep']]
        ax[1].plot(mus, [v['exy_mean'] for v in out['runs'][n]['sweep'].values()], 'o-', ms=3, label=n)
    ax[1].set_xlabel('μ'); ax[1].set_title('friction sweep: speed error (m/s)'); ax[1].legend(fontsize=7)
    ax[2].bar(x, [out['runs'][n]['push_threshold_Ns'] for n in names], color=fs.C['good'])
    ax[2].set_title('push survived, both directions (N s)')
    w = 0.25
    for j, dm in enumerate(masses):
        ax[3].bar(x + (j - 1) * w, [out['runs'][n]['mass'][f'{dm:+g}']['exy_mean'] if out['runs'][n]['mass'][f'{dm:+g}']['exy_mean'] is not None else 0
                                    for n in names], w, label=f'base {dm:+g} kg')
    ax[3].set_title('base mass: speed error, 3 commands (m/s)'); ax[3].legend(fontsize=7)
    for a in (ax[0], ax[2], ax[3]):
        a.set_xticks(x, names)
    fig.suptitle(f'DR ablation at {STEP / 1e6:.1f} M steps (one seed each)', fontsize=10)
    fs.save(fig, HERE / 'figures' / 'step6_ablation')


if __name__ == '__main__':
    main()
