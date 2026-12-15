"""Exploratory analysis registered in PREREG addendum 6: can a linear model recover body velocity from 0.3 s of
proprioception, and are its error bars calibrated?

Data: CPU MuJoCo rollouts of an NH policy (15 stacked frames, no base velocity). Features: the policy's own observation
history without the command (15 frames x 42 numbers = 630), as NumpyPolicy.obs builds it. Target: body-frame vx, vy from
MuJoCo's free-joint velocity (battery.rollout's 'v'). Train: the battery course B1 (26 s) and its pushes B2 (each 6 s).
Test: the command grid B3 (each 6 s), commands the fit never saw. The first 15 control steps of each rollout (history not
yet full) are dropped.

Model: Bayesian linear regression per output with a Gaussian prior w ~ N(0, alpha^-1 I) on standardised features.
alpha and the noise precision beta are set by evidence maximisation (MacKay's fixed-point updates, Bishop PRML 3.5.2).
Predictive variance s^2(x) = 1/beta + x^T S x with S = (alpha I + beta X^T X)^-1 (PRML eq. 3.59).
Reported: test RMSE per output, the mean of z^2 = e^2 / s^2 (1 when calibrated), and the fraction of |z| < 1.96 (0.95 when
calibrated and Gaussian).

Smoke (--smoke), known answers written before running:
  V1 estimator, synthetic data y = X w + N(0, 0.05^2) with X ~ N(0, I) of the real feature width: fitted noise sd within
     5 % of 0.05, test mean z^2 within 0.9 to 1.1, coverage within 0.93 to 0.97
  V2 pipeline on a real checkpoint (default runs/NH_smoke/final.npz): feature width 630 = 15 x (45 - 3), and target v
     equals the battery's logged body velocity for the same rollout bit for bit
usage: .venv-eval/bin/python dynamics/velocity_from_history.py [--smoke] [npz=runs/NH_s0/final.npz]"""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import battery as B, go2_model  # noqa: E402


def blr(X, Y, iters=200):
    """Evidence-maximised Bayesian linear regression, one output column at a time. Returns a predict(X) -> (mean, var)."""
    mu, sd = X.mean(0), X.std(0) + 1e-8; Xs = (X - mu) / sd; ym = Y.mean(0)
    n, p = Xs.shape; U, s2, Vt = np.linalg.svd(Xs.T @ Xs)
    models = []
    for j in range(Y.shape[1]):
        y = Y[:, j] - ym[j]; alpha, beta = 1.0, 1.0 / max(y.var(), 1e-12)
        for _ in range(iters):
            lam = beta * s2; S_inv = alpha * np.eye(p) + beta * Xs.T @ Xs
            m = beta * np.linalg.solve(S_inv, Xs.T @ y)
            gamma = float(np.sum(lam / (lam + alpha)))
            alpha_new = gamma / float(m @ m); beta_new = (n - gamma) / float(np.sum((y - Xs @ m) ** 2))
            done = abs(alpha_new - alpha) < 1e-8 * alpha and abs(beta_new - beta) < 1e-8 * beta
            alpha, beta = alpha_new, beta_new
            if done:
                break
        S = np.linalg.inv(alpha * np.eye(p) + beta * Xs.T @ Xs)
        models.append((m, S, beta, alpha, gamma))

    def predict(Xn):
        Z = (Xn - mu) / sd
        mean = np.stack([Z @ m + ym[j] for j, (m, S, b, a, g) in enumerate(models)], 1)
        var = np.stack([1.0 / b + np.einsum('ij,jk,ik->i', Z, S, Z) for (m, S, b, a, g) in models], 1)
        return mean, var
    predict.info = [dict(alpha=a, noise_sd=float(1 / np.sqrt(b)), gamma=g) for (m, S, b, a, g) in models]
    return predict


def scores(Y, mean, var):
    e = Y - mean; z2 = e ** 2 / var
    return dict(rmse=np.sqrt((e ** 2).mean(0)).tolist(), mean_z2=z2.mean(0).tolist(),
                coverage95=(np.sqrt(z2) < 1.96).mean(0).tolist(), n=int(len(Y)))


def rollouts(npz, which):
    """(features, targets) from rollouts that log the policy's own observation (history) at every control step."""
    pi = B.Policy(npz); assert pi.H > 1 and not pi.linvel, 'needs an NH export (history, no base velocity)'
    F = 45; m = go2_model.model('repo'); Xs, Ys = [], []
    obs_log = []
    orig = pi.obs

    def logged(d, a, c):
        o = orig(d, a, c); obs_log.append(o.copy()); return o
    pi.obs = logged
    cases = []
    if 'train' in which:
        f, T = B.sched_fn(B.COURSE); cases.append((f, T, None))
        for J in B.PUSHES:
            for s in (1, -1):
                f, _ = B.sched_fn([(6.0, (0.5, 0, 0))]); cases.append((f, 6.0, (2.0, J, s)))
    if 'test' in which:
        for c in B.GRID:
            f, _ = B.sched_fn([(6.0, c)]); cases.append((f, 6.0, None))
    fell = 0
    for f, T, push in cases:
        obs_log.clear(); r = B.rollout(m, pi, f, T, push=push)
        n = min(len(obs_log), len(r['v']))
        O = np.array(obs_log[:n]).reshape(n, pi.H, F)[:, :, :F - 3].reshape(n, -1)   # drop the command from every frame
        Xs.append(O[pi.H:]); Ys.append(np.asarray(r['v'])[:n, :2][pi.H:])
        fell += r['fell_t'] is not None
    return np.concatenate(Xs), np.concatenate(Ys), fell, r


def smoke(npz):
    res = {}
    rng = np.random.default_rng(0); p = 630; w = rng.normal(size=(p, 2)) * 0.02
    X = rng.normal(size=(6000, p)); Y = X @ w + rng.normal(size=(6000, 2)) * 0.05
    Xt = rng.normal(size=(3000, p)); Yt = Xt @ w + rng.normal(size=(3000, 2)) * 0.05
    pr = blr(X, Y); sc = scores(Yt, *pr(Xt))
    res['V1'] = dict(noise_sd=[i['noise_sd'] for i in pr.info], **sc)
    res['V1']['pass_'] = (all(abs(s / 0.05 - 1) < 0.05 for s in res['V1']['noise_sd'])
                          and all(0.9 < z < 1.1 for z in sc['mean_z2']) and all(0.93 < c < 0.97 for c in sc['coverage95']))
    pi = B.Policy(npz); f, T = B.sched_fn(B.COURSE[:3]); m = go2_model.model('repo')
    r1 = B.rollout(m, pi, f, 6.0)
    # the same 6 s rollout through the logging path
    obs_log = []; pi2 = B.Policy(npz); orig = pi2.obs
    pi2.obs = lambda d, a, c: (obs_log.append(orig(d, a, c).copy()), obs_log[-1])[1]
    r3 = B.rollout(m, pi2, f, 6.0)
    res['V2'] = dict(width=int(len(obs_log[-1]) - 3 * pi.H), want=15 * 42, v_identical=bool(np.array_equal(r1['v'], r3['v'])))
    res['V2']['pass_'] = res['V2']['width'] == 630 and res['V2']['v_identical']
    res['all_pass'] = all(v['pass_'] for v in res.values() if isinstance(v, dict))
    return res


def main(npz, smoke_only):
    out = pathlib.Path(npz).parent / 'velocity_from_history.json'
    res = dict(smoke=smoke('runs/NH_smoke/final.npz' if smoke_only else npz))
    print(json.dumps(res['smoke'], indent=1, default=float))
    if not res['smoke']['all_pass']:
        sys.exit('smoke FAIL')
    if smoke_only:
        return
    X, Y, fell_tr, _ = rollouts(npz, ('train',)); Xt, Yt, fell_te, _ = rollouts(npz, ('test',))
    pr = blr(X, Y); res |= dict(npz=str(npz), n_train=len(X), n_test=len(Xt), falls_train=fell_tr, falls_test=fell_te,
                                fit=pr.info, train=scores(Y, *pr(X)), test=scores(Yt, *pr(Xt)),
                                baseline_zero_rmse=np.sqrt((Yt ** 2).mean(0)).tolist())
    print(json.dumps({k: v for k, v in res.items() if k != 'smoke'}, indent=1, default=float))
    out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    main(args[0] if args else str(HERE.parent / 'runs' / 'NH_s0' / 'final.npz'), '--smoke' in sys.argv)
