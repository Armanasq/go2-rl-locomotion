"""PPO on MuJoCo Playground's Unitree G1 joystick task (G1JoystickFlatTerrain), in .venv-hum (Playground 0.1.0, MuJoCo/MJX
3.4.0, brax 0.13.0, JAX 0.8.3; humanoid_requirements.lock), GPU1. DECISIONS D20.

The environment, reward, domain randomisation and PPO settings are Playground's own, unchanged
(locomotion_params.brax_ppo_config and registry.get_domain_randomizer): this study did not design them. One option is this
study's: --no_linvel removes the pelvis linear velocity (3 numbers) from the policy observation 'state', as N does for the
Go2 (D17); the critic's 'privileged_state' is unchanged.

Writes humanoid/runs/<name>/: config.json, progress.jsonl, ckpt_<steps>.pkl at every evaluation, final.pkl.
usage: XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=1 .venv-hum/bin/python humanoid/train_g1.py --name G1 [...]"""
import argparse, functools, json, os, pathlib, pickle, time
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np
import jax
from brax.training.agents.ppo import train as ppo, networks as ppo_networks
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params
from mujoco_playground._src.locomotion.g1 import joystick as G1J

ENV = 'G1JoystickFlatTerrain'
HERE = pathlib.Path(__file__).resolve().parent


class G1NoLinvel(G1J.Joystick):
    """Playground's G1 joystick task with the first 3 numbers of 'state' (noisy pelvis linear velocity) removed."""

    def _get_obs(self, data, info, contact):
        obs = super()._get_obs(data, info, contact)
        return obs | {'state': obs['state'][3:]}


def load(no_linvel, cfg=None):
    cfg = cfg or registry.get_default_config(ENV)
    if not no_linvel:
        return registry.load(ENV, config=cfg)
    return G1NoLinvel(task='flat_terrain', config=cfg)


def to_np(tree):
    return jax.tree_util.tree_map(lambda x: np.asarray(x), tree)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--num_timesteps', type=int, default=None, help="default: Playground's 200 M")
    ap.add_argument('--num_envs', type=int, default=None)
    ap.add_argument('--num_evals', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no_linvel', action='store_true')
    a = ap.parse_args()
    out = HERE / 'runs' / a.name; out.mkdir(parents=True, exist_ok=True)
    p = locomotion_params.brax_ppo_config(ENV).to_dict(); net = p.pop('network_factory')
    for k in ('num_timesteps', 'num_envs', 'num_evals'):
        if getattr(a, k) is not None:
            p[k] = getattr(a, k)
    p['batch_size'] = min(p['batch_size'], p['num_envs'])
    env_cfg = registry.get_default_config(ENV)
    cfg = dict(args=vars(a), ppo=p, net=net, env=env_cfg.to_dict(), jax=jax.__version__, devices=str(jax.devices()),
               cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), date_u=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    (out / 'config.json').write_text(json.dumps(cfg, indent=1, default=str))
    env, eval_env = load(a.no_linvel), load(a.no_linvel)
    total = p['num_timesteps']; t0 = time.time(); log = open(out / 'progress.jsonl', 'a')

    def progress(step, metrics):
        m = {k: float(np.asarray(v)) for k, v in metrics.items()}
        el = time.time() - t0; frac = step / total; eta = el / frac * (1 - frac) if frac > 0 else float('nan')
        log.write(json.dumps(dict(step=int(step), wall_s=el, **m)) + '\n'); log.flush()
        if 'eval/episode_reward' in m:
            print(f'[{time.strftime("%H:%M:%SZ", time.gmtime())}] step {step:>11,d} ({100 * frac:5.1f}%) wall {el / 60:6.1f} min '
                  f'ETA {eta / 60:6.1f} min | eval reward {m["eval/episode_reward"]:8.2f} len {m.get("eval/avg_episode_length", float("nan")):6.1f}'
                  f' | sps {m.get("training/sps", float("nan")):9.0f}', flush=True)

    def save_params(step, make_policy, params):
        with open(out / f'ckpt_{int(step):011d}.pkl', 'wb') as f:
            pickle.dump(dict(step=int(step), params=to_np(params), net=net, no_linvel=a.no_linvel), f)

    num_timesteps = p.pop('num_timesteps')
    _, params, _ = ppo.train(
        environment=env, eval_env=eval_env, num_timesteps=num_timesteps, seed=a.seed,
        network_factory=functools.partial(ppo_networks.make_ppo_networks, **net), progress_fn=progress,
        policy_params_fn=save_params, randomization_fn=registry.get_domain_randomizer(ENV),
        wrap_env_fn=wrapper.wrap_for_brax_training, log_training_metrics=True, **p)
    with open(out / 'final.pkl', 'wb') as f:
        pickle.dump(dict(step=num_timesteps, params=to_np(params), net=net, no_linvel=a.no_linvel), f)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
