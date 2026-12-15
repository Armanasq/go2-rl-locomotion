"""Checks and the one figure behind site/pages/formulation.html.

Two modes, each a smoke test with its pass criteria written here before the first run:

  checks  (run in .venv-rl, on CPU: CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu .venv-rl/bin/python site/figscripts/formulation.py checks)
    K1 GAE. brax 0.14.2 ppo/losses.compute_gae on a 6-step example (gamma 0.97, lambda 0.95, no termination or
       truncation). Known answer: the lambda-return written as an explicit double sum in float64,
       vs_t = V_t + sum_{l=0}^{T-1-t} (gamma lambda)^l delta_t+l, delta_t = r_t + gamma V_t+1 - V_t (V_T = bootstrap).
       Pass: |vs - hand| <= 1e-5. Second known answer, lambda = 1: vs_t = sum_l gamma^l r_t+l + gamma^(T-t) V_boot,
       also <= 1e-5. The advantage brax returns is compared with two candidates, the GAE sum vs_t - V_t and the
       one-step form r_t + gamma vs_t+1 - V_t; the page states whichever matches to 1e-5 (one must, or FAIL).
    K2 tanh-Gaussian log-likelihood. brax NormalTanhDistribution.log_prob(params, u) on 200 random (params, u). Known
       answer: scipy.stats.norm.logpdf(u, mu, s) - log(1 - tanh(u)^2), s = log(1 + e^p) + 0.001, summed over 12
       dimensions. Pass: relative error <= 1e-4 (float32). mode(params) = tanh(mu) to 1e-6.
    K3 epoch length. brax's formula ceil(T / ((num_evals - 1) * 163 840 * max(resets, 1))) with run A (21, 10), A3/C
       (10, 10) and Cd (91, 1). Known answer: the checkpoint file names on disk (written by train.py at every eval):
       spacing = epoch steps * 163 840 * resets. Pass: exact equality for A, A3, C, Cd; final step of A3 and C
       206 438 400.
    K4 network and observation sizes. Each run's last checkpoint (final.pkl, or the last ckpt for runs stopped early).
       Known answer: hand count from go2_env._obs: state 48; privileged 48 + 3 + 3 + 12 + 4 + 4 + 4 + 2 = 80, + 1 if
       dr_friction, + 1 if dr_mass (from the run's config.json). Policy kernels 48x512, 512x256, 256x128, 128x24;
       value last kernel 128x1. Pass: exact.
    K5 physics rates. The compiled repo model (go2_model.model('repo')). Known answer: the MJCF sets no timestep, so
       MuJoCo's documented default 0.002 s applies; ctrl_dt 0.02 / 0.002 = 10 physics steps, pd_dt 0.004 = 2 steps,
       5 PD ticks per policy step; home keyframe joints (0, 0.9, -1.8) x 4; motor ctrlrange 23.7 (hip, thigh) and
       45.43 N m (knee) as in go2.xml. Pass: exact (timestep to 1e-12).
  Any warning printed during the checks is a finding and is reported.

  figure  (run in .venv-eval: .venv-eval/bin/python site/figscripts/formulation.py figure)
    The tracking reward w r(e) against speed error e, for the broad kernel alone (sigma 0.25, weight 1.0; A3, B) and
    for run C's sum with the fine kernel (sigma_f 0.01, weight 1.0). Known answers checked before plotting:
    exp(-0.1^2 / 0.25) = 0.96079 (REPORT step 7: "a 0.1 m/s error costs 4 %") and exp(-0.1^2 / 0.01) = exp(-1)
    (test_go2_env.test_tracking_fine_kernel). Pass: both to 1e-9. Writes figures/site/formulation_kernels.{svg,png}.
"""
import json, math, pathlib, sys, warnings

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
GAMMA, LAM = 0.97, 0.95
results, fails = {}, []


def check(name, ok, **info):
    results[name] = dict(ok=bool(ok), **info)
    print(('PASS ' if ok else 'FAIL ') + name, json.dumps(info, default=float))
    if not ok:
        fails.append(name)


def k1_gae():
    import numpy as np, jax.numpy as jnp
    from brax.training.agents.ppo import losses
    rng = np.random.default_rng(0)
    T = 6
    r = rng.uniform(0, 0.05, T); V = rng.uniform(0.5, 1.5, T); Vb = 1.1
    for lam in (LAM, 1.0):
        vs, adv = losses.compute_gae(truncation=jnp.zeros((T, 1)), termination=jnp.zeros((T, 1)),
                                     rewards=jnp.array(r[:, None], jnp.float32), values=jnp.array(V[:, None], jnp.float32),
                                     bootstrap_value=jnp.array([Vb], jnp.float32), lambda_=lam, discount=GAMMA)
        vs = np.asarray(vs)[:, 0].astype(float); adv = np.asarray(adv)[:, 0].astype(float)
        Vn = np.append(V[1:], Vb)
        delta = r + GAMMA * Vn - V
        gae = np.array([sum((GAMMA * lam) ** l * delta[t + l] for l in range(T - t)) for t in range(T)])
        hand_vs = V + gae
        if lam == 1.0:   # Monte Carlo return with bootstrap, an independent closed form
            mc = np.array([sum(GAMMA ** l * r[t + l] for l in range(T - t)) + GAMMA ** (T - t) * Vb for t in range(T)])
            check('K1b lambda=1 vs = discounted return + bootstrap', np.abs(vs - mc).max() <= 1e-5,
                  max_err=np.abs(vs - mc).max())
            continue
        check('K1a vs = lambda-return (double sum)', np.abs(vs - hand_vs).max() <= 1e-5, max_err=np.abs(vs - hand_vs).max())
        vs_next = np.append(hand_vs[1:], Vb)
        one_step = r + GAMMA * vs_next - V
        e_gae, e_one = np.abs(adv - gae).max(), np.abs(adv - one_step).max()
        form = 'gae_sum' if e_gae <= 1e-5 else ('one_step_on_lambda_return' if e_one <= 1e-5 else 'neither')
        # one_step_t = delta_t + gamma * gae_t+1, while gae_t = delta_t + gamma*lambda * gae_t+1
        check('K1c advantage form identified', form != 'neither', form=form, err_vs_gae_sum=e_gae,
              err_vs_one_step=e_one, adv=adv.tolist(), gae_sum=gae.tolist())


def k2_tanh():
    import numpy as np, jax.numpy as jnp
    from scipy.stats import norm
    from brax.training import distribution
    d = distribution.NormalTanhDistribution(event_size=12)
    rng = np.random.default_rng(1)
    P = rng.normal(0, 1.5, (200, 24)); U = rng.normal(0, 1.2, (200, 12))
    lp = np.asarray(d.log_prob(jnp.array(P, jnp.float32), jnp.array(U, jnp.float32))).astype(float)
    mu, p = P[:, :12], P[:, 12:]
    s = np.log1p(np.exp(p)) + 0.001
    hand = (norm.logpdf(U, mu, s) - np.log(1 - np.tanh(U) ** 2)).sum(1)
    rel = np.abs(lp - hand) / np.maximum(np.abs(hand), 1.0)
    check('K2a tanh-Gaussian log_prob', rel.max() <= 1e-4, max_rel_err=rel.max())
    mode = np.asarray(d.mode(jnp.array(P, jnp.float32))).astype(float)
    check('K2b mode = tanh(mu)', np.abs(mode - np.tanh(mu)).max() <= 1e-6, max_err=np.abs(mode - np.tanh(mu)).max())


def k3_epochs():
    import numpy as np
    per = 256 * 20 * 32   # batch_size (8192 // 32) * unroll_length * num_minibatches
    out = {}
    for run in ('A', 'A3', 'C', 'Cd'):
        c = json.loads((ROOT / 'runs' / run / 'config.json').read_text())
        ne, res = c['args']['num_evals'], c['ppo']['num_resets_per_eval']
        bs = c['args']['num_envs'] // c['ppo']['num_minibatches']
        steps = int(np.ceil(c['args']['num_timesteps'] / ((ne - 1) * bs * 20 * 32 * max(res, 1))))
        ck = sorted(int(p.stem.split('_')[1]) for p in (ROOT / 'runs' / run).glob('ckpt_*.pkl'))
        spacing = {b - a for a, b in zip(ck, ck[1:])}
        exp = steps * per * max(res, 1)
        out[run] = dict(train_steps_per_epoch=steps, policy_steps_between_resets=steps * 20, seconds=steps * 20 * 0.02,
                        spacing=sorted(spacing), expected=exp, last=ck[-1], n=len(ck))
        check(f'K3 {run} epoch', bs * 20 * 32 == per and spacing == {exp}, **out[run])
    check('K3 final step A3 and C', out['A3']['last'] == out['C']['last'] == 206_438_400, A3=out['A3']['last'],
          C=out['C']['last'])


def k4_shapes():
    import pickle
    import numpy as np
    last = dict(A='ckpt_00103219200.pkl', A2='ckpt_00091750400.pkl', B1='ckpt_00114688000.pkl',
                B2='ckpt_00114688000.pkl', B3='ckpt_00114688000.pkl')
    for run in ('A', 'A2', 'A3', 'B', 'B1', 'B2', 'B3', 'C', 'D'):
        env = json.loads((ROOT / 'runs' / run / 'config.json').read_text())['env']
        with open(ROOT / 'runs' / run / last.get(run, 'final.pkl'), 'rb') as f:
            ck = pickle.load(f)
        norm, pol, val = ck['params'][0], ck['params'][1]['params'], ck['params'][2]['params']
        priv_hand = 80 + int(env['dr_friction'] is not None) + int(env['dr_mass'] is not None)
        got = dict(state=np.shape(norm.mean['state']), priv=np.shape(norm.mean['privileged_state']),
                   pol=[np.shape(pol[f'hidden_{i}']['kernel']) for i in range(4)],
                   val_last=np.shape(val['hidden_3']['kernel']), val_first=np.shape(val['hidden_0']['kernel']))
        ok = (got['state'] == (48,) and got['priv'] == (priv_hand,)
              and got['pol'] == [(48, 512), (512, 256), (256, 128), (128, 24)] and got['val_last'] == (128, 1)
              and got['val_first'] == (priv_hand, 512))
        check(f'K4 {run} sizes', ok, priv_hand=priv_hand, **{k: str(v) for k, v in got.items()})


def k5_rates():
    import numpy as np
    import go2_model
    m = go2_model.model('repo')
    dt = m.opt.timestep
    n_sub, n_hold = round(0.02 / dt), round(0.004 / dt)
    home = np.asarray(m.key_qpos[0][7:])
    cr = np.asarray(m.actuator_ctrlrange)
    ok = (abs(dt - 0.002) < 1e-12 and n_sub == 10 and n_hold == 2 and n_sub // n_hold == 5
          and np.array_equal(home, np.tile([0.0, 0.9, -1.8], 4))
          and np.allclose(cr[:, 1], np.tile([23.7, 23.7, 45.43], 4)) and m.nu == 12)
    check('K5 physics rates and limits', ok, timestep=dt, n_sub=n_sub, n_hold=n_hold, home=home.tolist(),
          ctrl_hi=cr[:, 1].tolist(), base_z=float(m.key_qpos[0][2]), total_mass=float(m.body_mass.sum()))


def figure():
    import numpy as np
    sys.path.insert(0, str(ROOT / 'dynamics'))
    import style
    import matplotlib.pyplot as plt
    broad = lambda e: np.exp(-e ** 2 / 0.25)   # noqa: E731  go2_env.r_tracking_lin_vel, sigma 0.25
    fine = lambda e: np.exp(-e ** 2 / 0.01)    # noqa: E731  sigma_f 0.01 (run C, D)
    check('F known answers', abs(broad(0.1) - 0.960789439) < 1e-9 and abs(fine(0.1) - math.exp(-1)) < 1e-9,
          broad_01=broad(0.1), fine_01=fine(0.1))
    if fails:
        return
    e = np.linspace(0, 1.0, 801)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.7))
    for ax, lim in zip(axs, (1.0, 0.15)):
        m = e <= lim
        ax.plot(e[m], broad(e[m]), color=style.RUN_COLOR['A3'], label='A to B3: 1.0 exp(-e²/0.25)')
        ax.plot(e[m], broad(e[m]) + fine(e[m]), color=style.RUN_COLOR['C'],
                label='C, D: 1.0 exp(-e²/0.25) + 1.0 exp(-e²/0.01)')
        ax.set_xlim(0, lim); ax.set_ylim(0, 2.05)
        ax.set_xlabel('planar speed error e (m/s)')
    axs[0].set_ylabel('weighted tracking term, w r(e)')
    axs[0].set_title('(a) 0 to 1 m/s'); axs[1].set_title('(b) 0 to 0.15 m/s')
    axs[1].legend(loc='lower left')
    style.FIG = ROOT / 'figures' / 'site'
    print('wrote', style.save(fig, 'formulation_kernels'))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'figure'
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always')
        if mode == 'checks':
            for f in (k1_gae, k2_tanh, k3_epochs, k4_shapes, k5_rates):
                f()
        else:
            figure()
    for w in W:
        print('WARNING (finding):', w.category.__name__, str(w.message)[:200], f'{w.filename}:{w.lineno}')
    print('SMOKE', 'PASS' if not fails else f'FAIL {fails}', f'({len(results)} checks, {len(W)} warnings)')
    sys.exit(1 if fails else 0)
