# Go2 RL locomotion: learning to walk from scratch with PPO on MJX

A Unitree Go2 learns to walk with no expert, no reference gait and no imitation data. A neural network policy starts from
random weights and is trained with proximal policy optimisation (PPO) on 8192 parallel copies of the robot on one GPU (MuJoCo
MJX, Warp backend). The trained policy is then evaluated in plain CPU MuJoCo against hand-designed and imitation-learned
controllers on identical commands. The best policy (run C) tracks module 16's 10 fixed commands with a mean speed error of 0.0120 m/s and no falls, lower
than the hand-designed controller it is compared with (0.0164 m/s), across friction 0.25 to 1.0 and lateral pushes up to
40 N s. Every number in this repository comes from a script in it, with the criteria written
before the run (PREREG.md) and every decision recorded with its evidence (DECISIONS.md).

**Website:** <https://armanasq.github.io/go2-rl-locomotion/> has the figures and videos, a learning-dynamics page with a
91-checkpoint explorer, the failure analysis, and the reproduction steps. It is built from `site/` by `site/build.py`.

**Video:** [Evolution of a Locomotion Policy During Reinforcement Learning](media/dynamics/Cd_progression.mp4) (48 s): 20
checkpoints of one training run, from random weights to the final policy, replayed in CPU MuJoCo under one condition
(forward 0.5 m/s, lateral push −30 N s at 2 s), next to the learning curve; falls and the regression at checkpoint 31 are
kept. Rebuild with `MUJOCO_GL=egl .venv-rl/bin/python -W error dynamics/progression_video.py` (`--smoke` for the 4-checkpoint
check).

This project builds on [go2-nav-sim](https://github.com/Armanasq/go2-nav-sim) (Go2 model loader, the pinned MuJoCo Menagerie
Go2 model, module 09's model-based trot and module 16's evaluation harness). It does not copy that code:
`scripts/setup.sh` checks it out at a pinned commit into `third_party/`. Inside go2-nav-sim's curriculum this work is
"module 16b", and the text below uses that name.

## Install

```bash
git clone https://github.com/Armanasq/go2-rl-locomotion.git && cd go2-rl-locomotion
scripts/setup.sh                                   # go2-nav-sim at the pinned commit + the Go2 model, into third_party/
python3 -m venv .venv-eval && .venv-eval/bin/pip install -r requirements-eval.txt    # evaluation: CPU MuJoCo, numpy
python3 -m venv .venv-rl && .venv-rl/bin/pip install -r requirements-rl.txt          # training: JAX CUDA 12, MJX Warp, brax
.venv-eval/bin/python -m pytest -q                 # acceptance tests against results.json
.venv-eval/bin/python validate.py A3               # re-measure run A3 on CPU MuJoCo (about 1 min)
```

Training needs an NVIDIA GPU with about 8 GB free (tested on an RTX 5070, 12 GB). Evaluation runs on any CPU. The trained
policies are in `runs/<name>/final.npz` (numpy) and `final.pkl` (brax).

## Repository layout

| Path | Contents |
|---|---|
| `go2_env.py`, `go2_model.py`, `train.py` | the MDP (brax environment on MJX/Warp), model variants, PPO training |
| `policy_np.py`, `export_check.py` | numpy export of a trained policy and its check against brax inference |
| `validate.py`, `evaluate.py`, `analyse.py`, `extend.py`, `ablate.py` | evaluation on CPU MuJoCo through go2-nav-sim module 16's harness |
| `render.py`, `render_saved.py`, `video_checkpoints.py`, `egl_guard.py` | videos (MuJoCo EGL) |
| `smoke/` | every smoke test, diagnosis and figure script, with its output |
| `runs/` | training logs (`progress.jsonl`), checkpoints exported to numpy, evaluation JSON |
| `figures/`, `media/` | figures and videos used by the documents |
| `PREREG.md`, `DECISIONS.md`, `REPORT.md`, `GPU_LEDGER.md` | criteria, decisions, step-by-step report, GPU-hours |
| `docs/tutorial.md` | the tutorial chapter |
| `paths.py`, `scripts/setup.sh` | where go2-nav-sim is found, and how it is fetched |
| `dynamics/` | learning-dynamics battery (B1 to B5) on every checkpoint, its smoke tests, figures, videos, stills |
| `humanoid/` | Unitree G1 on MuJoCo Playground's joystick task (D20, D21): training, evaluation and their smoke tests, `.venv-hum` lock file |
| `scripts/` | setup, run queues and pipelines (each logs to `runs_*.log` and appends to `GPU_LEDGER.md`) |
| `site/`, `.github/workflows/pages.yml` | the website: pages, claim tables (every number with its source), figure scripts, build and checks |


## Objective

Module 16 taught the Go2 to walk by imitating module 09 and by tuning module 09's parameters. This module removes the teacher.
A neural network policy starts from random weights and learns to walk only from a reward. There is no expert, no reference
gait, no phase clock and no imitation data. The method is proximal policy optimisation (PPO) with 8192 simulated robots in
parallel on one GPU (MuJoCo MJX with the Warp backend), trained on the repository's own `scene.xml`. The trained policy is then
run in plain CPU MuJoCo through module 16's evaluation harness, so every result is a sim-to-sim result.

Afterwards you can:
- write a velocity-tracking MDP for a legged robot;
- derive the PPO update you are running;
- check a reward before spending GPU time on it;
- read the training curves of a run that will not walk, and tell why.

The registered criteria are in [PREREG.md](PREREG.md); every decision with its evidence is in [DECISIONS.md](DECISIONS.md); the
step-by-step report with all intermediate evidence is [REPORT.md](REPORT.md).

## Prerequisites

- [Module 09](https://github.com/Armanasq/go2-nav-sim/blob/83fcb8558122515fef814be97dc38eadeb45e69c/modules/m09_locomotion/README.md): the hand-built trot used as the known answer for tracking and for the reward check.
- [Module 16](https://github.com/Armanasq/go2-nav-sim/blob/83fcb8558122515fef814be97dc38eadeb45e69c/modules/m16_learning/README.md): the MDP vocabulary, the evaluation harness (`learning.rollout`, `EVAL_CMDS`, the
  friction sweep), and the controllers compared against here.
- Probability: expectations, the log-derivative trick, the Gaussian log-density.
- Python: numpy. JAX only to read `go2_env.py` and `train.py`, which run in their own venv (`.venv-rl`).

## Theory

### The task

The robot gets a command $c = (v_x^*, v_y^*, \omega_z^*)$ and should move at that body velocity. Every $\Delta t = 20$ ms the
policy $\pi_\theta(a \mid o)$ sees an observation $o \in \mathbb{R}^{48}$:
- body linear velocity 3, gyro 3, gravity in the body frame 3;
- joint angles minus home 12, joint rates 12;
- the last action 12, the command 3.

It outputs $a \in [-1, 1]^{12}$, and the joints are driven toward $q^* = q_{\text{home}} + 0.5\,a$ by a PD law
$\tau = K_p (q^* - q) - K_d \dot q$, with $K_p = 35$ N m/rad and $K_d = 0.5$ N m s/rad, recomputed every 4 ms. The reward is a
sum of terms $r = \Delta t \max(0, \sum_i w_i\, r_i)$. The main terms:

$$r_{\text{lin}} = \exp\!\left(-\frac{\lVert v^*_{xy} - v_{xy}\rVert^2}{\sigma}\right),\quad
r_{\text{yaw}} = \exp\!\left(-\frac{(\omega^*_z - \omega_z)^2}{\sigma}\right),\quad \sigma = 0.25,$$

$$r_{\text{pose}} = \exp\!\Big(-\sum_j k_j (q_j - q_{\text{home},j})^2\Big),\quad
c_{\text{energy}} = \sum_j |\dot q_j|\,|\tau_j|,\quad
c_{\text{clear}} = \sum_{\text{feet}} |z_f - h_{\max}|\,\sqrt{\lVert \dot p_{f,xy}\rVert}.$$

Every term, its weight and its source are in `go2_env.py:56`–`137` and the step 2 table of [REPORT.md](REPORT.md). An episode
ends after 1000 steps (20 s) or on module 16's fall test: base height below 0.15 m, or tilt above 60°.

### Policy gradient

The objective is the expected discounted return $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\big[\sum_t \gamma^t r_t\big]$ with
$\gamma = 0.97$. The log-derivative trick, $\nabla_\theta p_\theta = p_\theta \nabla_\theta \log p_\theta$, applied to the
trajectory density (the dynamics do not depend on $\theta$) gives

$$\nabla_\theta J = \mathbb{E}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid o_t)\, A_t\Big],$$

where $A_t$ is any advantage estimate: the return from $t$ minus a baseline that does not depend on $a_t$. Subtracting the
baseline leaves the expectation unchanged, because $\mathbb{E}_{a \sim \pi}[\nabla_\theta \log \pi_\theta(a\mid o)] =
\nabla_\theta \int \pi_\theta = 0$, and it lowers the variance.

### Generalised advantage estimation

A value network $V_\phi(s)$ estimates the return from state $s$. The critic reads an 80-number privileged state, which adds
the noise-free velocities, contact flags, foot heights and actuator forces to the observation. From the temporal-difference
error $\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$, GAE (Schulman et al., 2016, eq. 16) is

$$\hat A_t = \sum_{l \ge 0} (\gamma \lambda)^l\, \delta_{t+l},\qquad \lambda = 0.95,$$

cut at the end of the 20-step unroll and bootstrapped there with $V_\phi$. With $\lambda = 0$ it is the one-step TD error (low
variance, biased by $V_\phi$); with $\lambda = 1$ it is the Monte Carlo return minus $V_\phi$ (unbiased, high variance).

brax's `compute_gae` (brax 0.14.2, `ppo/losses.py`) computes the λ-returns $v^s_t = V_\phi(s_t) + \hat A_t$ as above, which
train the critic, but the advantage it returns to the policy loss is $r_t + \gamma v^s_{t+1} - V_\phi(s_t) = \delta_t +
\gamma \hat A_{t+1}$, not $\hat A_t = \delta_t + \gamma\lambda \hat A_{t+1}$. At $\lambda = 0.95$ that is
$\hat A_t/\lambda - \delta_t (1-\lambda)/\lambda = 1.053\,\hat A_t - 0.053\,\delta_t$. Per-minibatch normalisation removes
most of the scale; the policy is trained with brax's version (DECISIONS D18).

### The PPO update

Each batch of $8192 \times 20$ transitions is used for four passes of 32 minibatches. After the first gradient step the data
no longer comes from the current policy, so PPO weights each sample by the ratio $\rho_t = \pi_\theta(a_t\mid o_t) /
\pi_{\theta_{\text{old}}}(a_t\mid o_t)$, and limits how far one batch can move the policy by clipping it (Schulman et al.,
2017, eq. 7):

$$L^{\text{clip}}(\theta) = -\mathbb{E}_t\big[\min(\rho_t \hat A_t,\ \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat A_t)\big],
\qquad \epsilon = 0.3.$$

For $\hat A_t > 0$ the objective stops rewarding increases of $\rho_t$ above $1 + \epsilon$; for $\hat A_t < 0$ it stops
rewarding decreases below $1 - \epsilon$. The full loss adds the value error and an entropy bonus (brax 0.14.2
`ppo/losses.py`):

$$L = L^{\text{clip}} + 0.5 \cdot 0.5\, \mathbb{E}_t\big[(V_\phi(s_t) - \hat R_t)^2\big] - 0.01\, \mathbb{E}_t\big[\mathcal H(\pi_\theta(\cdot\mid o_t))\big],$$

with advantages normalised per minibatch, Adam at $3\times10^{-4}$ and the gradient norm clipped at 1. The policy is a Gaussian
squashed by tanh. The network outputs 24 numbers: 12 means $\mu$ and 12 standard deviations
$\operatorname{softplus}(\cdot) + 0.001$. The deterministic action used for evaluation is $\tanh(\mu)$.

### Worked example on the Go2: does the reward prefer walking?

PPO climbs the reward it is given. If standing still scores higher than walking, a policy that has found standing has no
gradient pulling it toward a gait. This can be checked before training, on any walking trajectory, using the reward code
itself (`smoke/diag_step4_reward_landscape.py`). The command is (0.5, 0, 0) m/s. Values are per 20 ms step, scaled terms,
mean over 2 to 6 s:

| | Module 09 trot (0.498 m/s) | PD hold of the home pose (0 m/s) |
|---|---|---|
| $w\,r_{\text{lin}}$ | 0.983 | 0.367 ($e^{-0.5^2/0.25} = 0.368$) |
| $w\,r_{\text{yaw}}$ | 0.474 | 0.500 |
| $w\,r_{\text{pose}}$ | 0.436 | 0.485 |
| $-0.001\,c_{\text{energy}}$ | −0.314 (module 09 spends 314 W of $\sum|\dot q||\tau|$) | 0.000 |
| $-2\,c_{\text{clear}}$ | −0.328 | −0.022 |
| total | 1.162 | **1.309** |

With Playground's Go1 weights, standing beats a gait that tracks the command. Runs A and A2 learned exactly that (Failure
analysis). Scaling the energy weight by 0.2 and the clearance weight by 0.25 gives 1.659 against 1.326. Run A3 with those two
changes walks.

## Implementation

| File | What it implements |
|---|---|
| `go2_model.py` | the repository's `scene.xml` through MjSpec (`model('repo')`, used for training and evaluation), and the cheap 'train' variant used only in step 0 and 1 comparisons |
| `go2_env.py:56`–`137` | every reward and cost term as a pure function, with its source (Playground P, legged_gym R) |
| `go2_env.py:140` `Go2Joystick` | the brax environment: reset (`:186`), PD loop and physics (`:224`, 2 × 2 ms per 4 ms tick, 5 ticks per policy step), observation (`:306`), domain randomisation (friction, base mass, velocity kicks; off by default) |
| `train.py` | brax PPO with Playground's Go1JoystickFlatTerrain settings; checkpoints, `progress.jsonl` with GPU memory accounting; `--graph_cache_max` (DECISIONS D7) |
| `policy_np.py` | export of a checkpoint to `.npz`; the policy forward pass in numpy (`NumpyPolicy`); `HarnessController`, the adapter that runs it inside module 16's `rollout` every 4 ms |
| `export_check.py` | numpy forward pass against brax's own inference (≤ 1e-5) |
| `evaluate.py` | module 16's `evaluate`, `summarise`, `EVAL_CMDS`, friction sweep and profiles, imported from module 16's file, not copied; push tests |
| `validate.py` | the experiment: P1 to P4 for every trained run, module 09 known answer, writes `results.json` |
| `analyse.py`, `render_saved.py`, `video_checkpoints.py` | step 5 figures and videos (tracking, gait, torque and power, sweep, pushes) |
| `smoke/` | every smoke test and diagnosis script, with its JSON output |

Design choices and the reason for each:
- **Train on the repository's own model.** MJX with the Warp backend runs the unmodified `scene.xml` (2 ms, elliptic cone,
  impratio 100, condim-6 feet, every collision geom) at 188 k policy steps/s for 8192 envs. That is 11 × the CPU rate and
  within 5 % of a simplified model (D3).
  - The policy therefore trains on the physics it is evaluated on.
  - Warp and CPU MuJoCo agree on a 1 s rollout to 0.00055 mm.
  - The simplified model differs from the real one by 23 mm on the same rollout.
- **Module 16's 4 ms torque hold.** The PD torque is recomputed every 4 ms in training, exactly as module 16's harness calls a
  controller. The policy runs at 50 Hz on top.
- **Evaluation in numpy on CPU** (D1): the module venv stays free of JAX, and the evaluation is module 16's own code.
- **Contact flag** = foot centre below radius + margin (23 mm), which is exactly MuJoCo's contact list (D4).

## Experiment

```bash
# training (one GPU, about 40 min each; .venv-rl: jax 0.12.1, mujoco-mjx/warp 4.1.0, brax 0.14.2)
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-rl/bin/python train.py --name A3 --num_timesteps 200000000 \
    --num_envs 8192 --num_evals 10 --graph_cache_max 2 --env "$(cat smoke/a3_env.json)"
# export and GPU-side checks
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-rl/bin/python export_check.py runs/A3/final.pkl
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-rl/bin/python smoke/smoke_sim2sim_trace.py runs/A3/final.npz 0.5 0 0
# evaluation on CPU MuJoCo (module venv, about 1 min)
.venv-eval/bin/python validate.py A3
.venv-eval/bin/python -m pytest -q
```

- Seed 0 for runs A to D.
- 200 M environment steps per run.
- Evaluation: module 16's 10 fixed commands (4 s each, last 2 s averaged), the friction sweep (μ ∈ {0.25 … 1.0} × 3 commands
  × 3 s), 10 random command profiles of 6 s, and lateral pushes while walking at 0.5 m/s.
- Load average during evaluation is recorded in `results.json`.

Extensions after the main study (DECISIONS D16 to D25; status on 16 Dec):

| Run | What it tests | Status |
|---|---|---|
| Cd | C again with a checkpoint every epoch (91), each scored by the battery: how walking emerges | done; P1 to P4 PASS, 0.0117 m/s |
| C_s1, C_s2 | seeds 1 and 2 of C | done; P1 to P4 PASS, 0.0129 and 0.0119 m/s |
| N_s0 to N_s2 | C without the base linear velocity in the policy observation | N_s0, N_s1, N_s2 done: P1 to P4 PASS, 0.0174, 0.0138 and 0.0235 m/s |
| NH_s0 to NH_s2 | as N, with the last 15 observations stacked | NH_s0, NH_s1, NH_s2 done: P1 to P4 PASS, 0.0165, 0.0143 and 0.0130 m/s |
| G1, G1nv | Playground's Unitree G1 joystick task, with this study's CPU evaluation; G1nv without pelvis velocity | done; G1 passes G1-P1 to P4 with weak turning; G1nv fails P2 and P4 (below) |

### Seeds and the hidden base velocity (PREREG addendum 6; `analyse_seeds.py`, `seeds.json`)

All nine runs pass P1 to P4, so C is seed-robust by the registered definition. P2 is the mean speed error on the 10 fixed
commands; push is the largest lateral impulse survived in both directions (N s); terrain is the fraction of the 65 terrain
rollouts survived.

| Group | P2 per seed (m/s) | P2 mean ± sd | Push per seed | Terrain per seed |
|---|---|---|---|---|
| C, base velocity observed | 0.0120, 0.0129, 0.0119 | 0.0123 ± 0.0006 | 40, 30, 30 | 0.97, 0.94, 0.82 |
| N, no base velocity | 0.0174, 0.0138, 0.0235 | 0.0182 ± 0.0049 | 30, 30, 30 | 0.98, 1.00, 1.00 |
| NH, no base velocity, 15 frames of history | 0.0165, 0.0143, 0.0130 | 0.0146 ± 0.0018 | 30, 30, 30 | 1.00, 0.97, 0.95 |

- H1: removing base velocity raises P2 by 0.0059 m/s, and the seed ranges of C and N do not overlap
- H2: history lowers P2 by 0.0036 m/s against N, but the ranges of N and NH overlap
- No significance test is claimed with three seeds per group

The deadband criterion (addendum 3) fails for all nine runs, because turning in place at 0.2 rad/s stays below the
band in every run. The hidden velocity adds a second failure that P2 does not show. All three N seeds miss a slow
translation command: N_s0 does not move at a lateral 0.1 m/s, N_s1 does not move at ±0.1 m/s forward, reaches 0.13 at
0.2 and 0.04 at a lateral 0.1, and N_s2 reaches −0.14 at −0.2. No NH seed and no C seed fails a translation command. With history, the policy tracks
slow translation again, which supports the reading that the N policies cannot sense low body speed from one frame of
proprioception. This is an observation on three seeds, not a tested mechanism.

### Humanoid: Playground's G1 (PREREG addendum 7; `humanoid/runs/G1/evaluate.json`)

Playground's G1JoystickFlatTerrain task as published, seed 0, 200 M steps in 97.8 min on one RTX 5070. Ten fixed commands
of 10 s, scored over 2 to 10 s, in MJX and in CPU MuJoCo:

| Check | Measured | Acceptance |
|---|---|---|
| G1-P1, falls in MJX | 0 of 10 | 0 |
| G1-P2, MJX mean speed error | 0.120 m/s | ≤ 0.15 (standing still: 0.346) |
| G1-P3, falls in CPU MuJoCo | 0 of 10 (0.125 m/s) | ≤ 1 |
| G1-P4, pelvis MJX against CPU at 0.5 s | 3.4 mm | ≤ 5 mm |

The G1 passes on a drift floor: on the zero command it still moves at about 0.11 m/s. It turns poorly. The mean yaw-rate
error is 0.205 rad/s, worse than standing still (0.15), and on ±0.5 rad/s turns the error is 0.40 to 0.42 rad/s.

G1nv, the same task without pelvis linear velocity in the policy observation (D26 to D28; `humanoid/runs/G1nv/evaluate.json`),
seed 0, 200 M steps on a shared GPU1:

| Check | G1 | G1nv | Acceptance |
|---|---|---|---|
| G1-P1, falls in MJX | 0 of 10 | 0 of 10 | 0 |
| G1-P2, MJX mean speed error | 0.120 m/s | **0.158 m/s, FAIL** | ≤ 0.15 |
| G1-P3, falls in CPU MuJoCo | 0 of 10 | 0 of 10 (0.157 m/s) | ≤ 1 |
| G1-P4, pelvis MJX against CPU at 0.5 s | 3.4 mm | **10.7 mm, FAIL** | ≤ 5 mm |

H4 (G1nv minus G1, one seed each, no significance claimed): +0.038 m/s in MJX mean speed error, 0 more CPU falls. G1nv's
speed error is higher on 9 of the 10 commands, and 0.148 m/s on the zero command. The P4 gap was tested
(`humanoid/diag/diag_trace_g1nv.py`): replaying the MJX actions open loop in CPU MuJoCo already gives 4.1 mm for G1nv
against 1.8 mm for G1, and a 1e-6 rad nudge grows to only 1e-4 mm in 0.5 s. So G1nv's motion makes the two simulators
differ more, and the feedback loop multiplies that by 2 to 3, as it does for G1. Which part of the motion does it is not
tested.

## Validation

| Check | Measured | Acceptance | Source |
|---|---|---|---|
| known answer: module 09 on the fixed commands, in this process | 0.016446 m/s (module 16: 0.016446) | equal to 1e-9 | `known_answer_m09` |
| P1 falls, 10 fixed commands (A3) | 0 | 0 | `runs.A3.P1`, `fixed.falls` |
| P2 mean speed error, fixed commands (A3) | 0.0297 m/s | ≤ 0.033 m/s | `runs.A3.fixed.exy_mean` |
| P3 falls, friction sweep (A3) | 0 / 21 | 0 | `runs.A3.sweep_falls` |
| P4 sim-to-sim: P1 to P3 on CPU MuJoCo, plus GPU vs CPU trace over the first 0.5 s, 3 commands (A3) | ≤ 0.0007 mm, ≤ 1e-5 rad | ≤ 2 mm, ≤ 0.02 rad | `runs.A3.sim2sim_traces` |
| numpy policy vs brax inference (A3) | 1.1e-6 | ≤ 1e-5 | `runs/A3/export_check.json`, `test_m16b.py` |

| P1 to P4, run B (friction, mass, kicks DR) | 0 falls; **0.0442 m/s**; 0/21; ≤ 0.0025 mm | as above | `runs.B`; P2 is a known miss (`KNOWN_MISSES`, D12) |
| P1 to P4, run C (second narrow tracking kernel, friction and kick DR) | 0; **0.0120 m/s**; 0/21; ≤ 0.00075 mm | as above | `runs.C`, all PASS |
| P1 to P4, run D (C plus turn-in-place sampling) | 0; **0.0118 m/s**; 0/21; ≤ 0.00078 mm | as above | `runs.D`, all PASS |
| no deadband (C-D, D-D): every grid command ≥ 0.1 m/s or ≥ 0.2 rad/s within max(0.05, 0.2\|c\|) | vx and vy pass; turning in place at ±0.2 rad/s fails (C and D) | PREREG addenda 3 and 4 | `runs/{C,D}/extend.json`; FAIL, cause partly found (D15) |
| lateral push survived while walking 0.5 m/s, A3 / B / C / D | 15 / 40 / 40 / 50 N s | none registered | `runs/<name>/eval_*pushes*.json` |

A3 is the third run (D8, D9). The registered reward (runs A and A2) did not walk; the thresholds did not move.

![MDP](figures/step2_mdp.png)

![tracking](figures/step5_A3_tracking.png)

![gait](figures/step5_A3_gait.png)

![sim-to-sim video](media/step5_A3_profile.gif) ([mp4](media/step5_A3_profile.mp4))

Comparison on identical commands, other controllers from module 16's `results.json`:

| Controller | Falls (10) | Mean speed error (m/s) | Max yaw-rate error (rad/s) | Sweep falls (21) |
|---|---|---|---|---|
| **PPO C, from scratch** | 0 | **0.0120** | 0.0298 | 0 |
| PPO D, from scratch | 0 | 0.0118 | 0.0676 | 0 |
| PPO A3, from scratch | 0 | 0.0297 | 0.0331 | 0 |
| module 09 | 0 | 0.0164 | 0.0015 | 2 |
| DAgger (imitates module 09) | 0 | 0.0166 | 0.0018 | 0 |
| module 09 + CEM gait | 0 | 0.0027 | 0.0013 | 0 |
| module 10 MPC | 0 | 0.0034 | 0.0011 | |

Mechanical power on the same 40 s profile: A3 68 W, C 82 W, D 79 W mean Σ|τ q̇|; module 09 241 W.

![C tracking](figures/step5_C_tracking.png)

## Failure analysis

### The registered reward taught the robot to stand

Runs A and A2 used Playground's Go1 reward weights. Both learned to stand and to turn on the spot, and never translated. Their
eval speed error stayed at 0.74 to 0.83 m/s for 103 M and 92 M steps; a robot that does not move scores 0.807. The checkpoint
video shows it: [A checkpoints](media/step4_A_checkpoints.mp4).

![A, A2, A3 curves](figures/step4_A_A2_A3_curves.png)

The cause, measured (Theory, worked example): with those weights, standing out-scores module 09's walking gait at a 0.5 m/s
command, 1.309 against 1.162 per step. The energy and foot-clearance costs cancel most of what tracking gains. A2 first tested
a different explanation, the reset period (D8), and it did not help. The two-scale change of A3 was chosen from the
measurement and checked on CPU before launch (1.659 against 1.326).

### A deadband below about 0.15 m/s, and a systematic undershoot

Sweeping commands continuously (`extend.py`, PREREG addendum 1) found what the 10 fixed commands could not: A3 does not move for
|vx| ≤ 0.1 m/s or for vy of 0.1 and 0.2 m/s, and turns at 0.04 rad/s when asked for 0.2. Above that it tracks across the
whole training range with no falls (−1.0 to 1.5 m/s, ±0.8 m/s lateral, ±1.2 rad/s).

![extensions](figures/step7_A3_extensions.png)

The reward explains both, once A3's own gait is held fixed. Command A3 a little higher, so that it walks exactly at the
target speed, and score that against its usual undershoot. With σ = 0.25 the two score the same to within ±0.013 per step,
from 0.1 to 0.5 m/s; at 0.1 m/s, standing still edges out both (DECISIONS D14). A flat reward gives PPO no gradient
toward the command. My first explanation compared A3 with module 09's gait, which mixed gait cost into tracking error; the
gait-fixed test above replaces it. Run C adds a second, narrow tracking kernel to fix this (REPORT, step 8).

### Lateral and backward commands, and yaw rate

A3's weakest commands are lateral +0.25 m/s (0.073 m/s error, it walks at about 0.18) and backward −0.3 m/s (0.050 m/s). Its
yaw-rate error is 0.02 to 0.03 rad/s, 10 to 20 times that of the model-based controllers. The training sampler gives lateral
commands up to 0.8 m/s but zeroes them with probability 0.75 (Playground's `b = 0.25`), so lateral walking is rarely
practised. This is a hypothesis, not measured.

### Tracking gets worse as friction rises

In the friction sweep A3 never falls, but its speed error rises from 0.024 m/s at μ 0.25 to 0.040 m/s at μ 1.0. Module 09,
DAgger and CEM show the opposite trend. At nominal μ 0.8, on the sweep's three commands, it is 0.036 m/s. The cause is not
measured.

![friction sweep](figures/step5_A3_friction_sweep.png)

### Infrastructure failures that cost GPU time

- Warp's default CUDA-graph cache grew by one graph per brax epoch and ran out of memory at exactly 6 881 280 steps, twice.
  Found by counting cached graphs; fixed by capping the cache at 2 (D7).
- `num_evals` also sets brax's reset period (D8).

## References

- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal policy optimization algorithms", arXiv:1707.06347,
  2017: eq. 7 (clipped surrogate), eq. 9 (combined loss).
- J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel, "High-dimensional continuous control using generalized advantage
  estimation", ICLR 2016: eq. 16 (GAE).
- N. Rudin, D. Hoeller, P. Reist, M. Hutter, "Learning to walk in minutes using massively parallel deep reinforcement learning",
  CoRL 2021: the reward terms, the tracking kernel width σ 0.25 and the soft-limit form, from its code
  (leggedrobotics/legged_gym 8fa29ac). The paper's main experiments use a rough-terrain curriculum; this study trains on flat ground.
- K. Zakka et al., "MuJoCo Playground", 2025, and google-deepmind/mujoco_playground f941964 `rss2025/`: Go1 joystick
  environment, reward weights, command sampler and PPO settings.
- Unitree, unitree_rl_gym 276801e, `go2_config.py`: Go2 gains and reward set.
- brax 0.14.2, `training/agents/ppo/{train,losses,networks}.py`: the PPO implementation used.

## Citation

If you use this work, please cite it (`CITATION.cff`) and the exact commit used.

Website: <https://armanasq.github.io/go2-rl-locomotion/>.

Author: Arman Asgharpoor Golroudbari.
