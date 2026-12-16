# Learn to walk with PPO

| | |
|---|---|
| Goal | Train the Go2 to walk from random weights with PPO and no expert, on 8192 parallel copies of the repository's own MuJoCo model on one GPU, and check the result in plain CPU MuJoCo with module 16's harness. |
| Time | 3 h: 45 min theory, 40 min per training run on an RTX 5070, 15 min evaluation, the rest reading the failures. |
| Before you start | [Module 09](https://github.com/Armanasq/go2-nav-sim/blob/83fcb8558122515fef814be97dc38eadeb45e69c/modules/m09_locomotion/README.md) (the hand-built trot), [module 16](https://github.com/Armanasq/go2-nav-sim/blob/83fcb8558122515fef814be97dc38eadeb45e69c/modules/m16_learning/README.md) (the MDP and the evaluation harness), a CUDA GPU with 12 GB, and the `.venv-rl` environment (below). |
| You will learn | how a velocity-tracking reward is built; what PPO computes; how to check a reward before training; why a run stands still for 100 M steps; how to tell a simulator problem from a learning problem. |

Module 16 taught the robot by imitation. Here nothing is imitated: the policy sees only a reward. Code, theory and every
measured number: [the README](../README.md); the full step-by-step record with every failure:
[REPORT.md](../REPORT.md); the decisions and their evidence: [DECISIONS.md](../DECISIONS.md).

```bash
scripts/setup.sh                                             # go2-nav-sim and the Go2 model, pinned (README, Install)
python3 -m venv .venv-rl && .venv-rl/bin/pip install -r requirements-rl.txt
python3 -m venv .venv-eval && .venv-eval/bin/pip install -r requirements-eval.txt
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-rl/bin/python train.py --name A3 --num_envs 8192 --num_evals 10 \
    --graph_cache_max 2 --env "$(cat smoke/a3_env.json)"
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-rl/bin/python export_check.py runs/A3/final.pkl
.venv-eval/bin/python validate.py A3
```

## Check the simulator before training

Training needs thousands of robots per second, and every one has to be the robot you will evaluate. Three checks came first.
Each had an answer known from outside the code under test.
- **Mass.** 15.21 kg, the sum of the 13 body masses.
- **The same 1 s rollout in MJX/Warp and in CPU MuJoCo.** They agree to 0.00055 mm on the repository's model. A simplified
  model of the kind most RL setups use differs from the real one by 23 mm on the same rollout. So this setup trains on the
  unmodified `scene.xml`, at 188 k policy steps/s, 11 × the CPU rate.
- **A PD hold of the standing pose.** It sinks 36 mm, and that is the physics, not a bug: a position controller has to deflect
  before it produces the torque that holds the body up. Kp × knee error converges to the statics torque of 6.18 N m. The
  policy learns the offset.

## The task and the reward

Every 20 ms the policy reads 48 numbers (body velocity, gyro, gravity direction, joint angles and rates, last action,
command) and outputs 12 joint-target offsets. A PD loop at 4 ms turns them into torque. The reward is MuJoCo Playground's Go1
joystick reward: velocity tracking $\exp(-e^2/0.25)$, a pose term, and costs on energy, foot clearance, slip, torque and
action rate. Every term has a unit test against a hand-computed value.

![MDP](../figures/step2_mdp.png)

## What PPO computes

The policy-gradient estimate is $\nabla_\theta J = \mathbb{E}[\nabla_\theta \log\pi_\theta(a\mid o)\,\hat A]$. The advantage
$\hat A$ comes from a value network through GAE ($\gamma = 0.97$, $\lambda = 0.95$). PPO reuses each batch for four passes and
stops the policy moving too far by clipping the probability ratio at $1 \pm 0.3$. The derivation is in the
[module README](../README.md#theory).

## Three runs: two stood still, one walked

| Run | Change | Result |
|---|---|---|
| A | Playground's settings | stands and turns; speed error 0.81 m/s for 103 M steps (a statue scores 0.807) |
| A2 | brax reset period halved back to Playground's | the same, 0.74 m/s at 92 M |
| A3 | energy weight × 0.2, clearance weight × 0.25 | walks: 0.19 m/s at 23 M, 0.09 at 92 M |

![training curves](../figures/step4_A_A2_A3_curves.png)

The reason was found by scoring a known walking gait with the reward code itself. A minute of CPU time takes module 09's trot
and a robot standing still through the reward functions, at a 0.5 m/s command:
- module 09's trot: 1.162 per step;
- standing still: **1.309** per step.

Standing won. PPO had found the better of the two behaviours its exploration reached. After the two weights changed, the
trot scored 1.659 against 1.326 for standing, and A3 walked. Do this check before every training run.

## The result, in a different simulator

A3 trained only in MJX/Warp (float32). It was evaluated in CPU MuJoCo (float64) through module 16's harness, on the
registered criteria:

| Check | Result | Acceptance |
|---|---|---|
| falls, 10 fixed commands | 0 | 0 |
| mean speed error | 0.0297 m/s | ≤ 0.033 m/s (2 × module 09) |
| falls, friction sweep μ 0.25 to 1.0 | 0 / 21 | 0 |
| GPU vs CPU, the same policy from the same start, first 0.5 s | ≤ 0.0007 mm | ≤ 2 mm |

![sim-to-sim](../media/step5_A3_profile.gif)

A diagonal trot emerged on its own, at about 2 Hz with a duty factor of 0.6. The policy uses 68 W of mechanical power, where
module 09 uses 241 W on the same commands. It survives lateral pushes up to 15 N s while walking. Module 09 still tracks
better (0.016 m/s), and the model-based MPC and CEM-tuned gaits are 5 to 10 × better again.

![gait](../figures/step5_A3_gait.png)

## The deadband the fixed commands missed

Sweeping commands continuously showed that A3 ignores commands below about 0.15 m/s and walks about 10 % slow everywhere.
The reward check explains it, once the gait is held fixed. Command A3 slightly faster, so that it walks exactly at the
target, and score both behaviours against the target. With σ = 0.25 they are within ±0.013 per step of each other from 0.1 to
0.5 m/s, and at 0.1 m/s standing still scores higher. PPO has nothing to climb toward the exact command. A narrower kernel
alone would remove the gradient far from the command (a 1 m/s error gives exp(−40)). The fix, run C, keeps the broad kernel
and adds a narrow one (σ 0.01) for precision near the command.

![extensions](../figures/step7_A3_extensions.png)

## Closing the gaps: runs C and D

Run C keeps the broad tracking kernel and adds a narrow one (σ 0.01), with friction and push randomisation. Its mean speed
error is 0.0120 m/s, below module 09's 0.0164, with no falls and a friction sweep that stays flat. The forward and lateral
deadband is gone.

Slow turns in place remained. At 0.2 rad/s C turned at 0.07, although its reward favoured turning correctly. The command
sampler produced such commands only 1.3 % of the time. Run D raised that to about 6 %, which fixed ±0.4 rad/s but not
±0.2 rad/s. That last gap is open, and the REPORT says so.

![C extensions](../figures/step7_C_extensions.png)

## Domain randomisation

Run B trains the same policy with randomised foot friction (0.2 to 1.2), base mass (−1 to +2 kg) and random velocity kicks.
It survives sideways pushes of 40 N s while walking, where A3 falls above 15 N s. But its tracking error rises to 0.044 m/s,
above the 0.033 registered before training: a miss, recorded and not re-thresholded.

One change at a time, all compared at 114.7 M steps (one seed each):

| Randomised | Fixed-command error (m/s) | Friction-sweep error (m/s) | Push survived (N s) |
|---|---|---|---|
| nothing (A3) | 0.027 | 0.030 to 0.035 | 15 |
| friction | 0.027 | **0.019 to 0.027** | 15 |
| mass | 0.038 | 0.038 to 0.054 | 15 |
| kicks | 0.031 | 0.028 to 0.034 | **50** |
| all three (B) | 0.048 | 0.044 to 0.053 | 45 |

![ablation](../figures/step6_ablation.png)

Each randomisation buys robustness on its own axis, and the cost lands on tracking. Mass randomisation bought nothing
measurable: even the policy trained without it carries an extra 4 kg without falling. Randomise against a test the nominal
policy fails, not by habit.

## Is it the seed? Three seeds, and a hidden velocity

One run per configuration cannot separate a method from a lucky seed. Before any of these runs started, the PREREG fixed
three seeds for C and two variants (addendum 6). N removes the base linear velocity from the policy's observation, which
a real Go2 does not measure directly. NH removes it too but gives the policy its last 15 observations, 0.3 s of
proprioception.

All nine runs pass P1 to P4. Mean speed error over the three seeds is 0.0123 m/s for C, 0.0182 for N and 0.0146 for NH.
C's three values lie between 0.0119 and 0.0129, and N's between 0.0138 and 0.0235, so removing the velocity costs
accuracy and widens the spread between seeds. History recovers part of that, but N's and NH's ranges overlap, and three
seeds do not support a firmer statement.

The fixed commands hide where the N policies fail. Every N seed ignores some slow translation command of 0.1 or 0.2 m/s:
asked to walk sideways at 0.1 m/s, N_s0 stands still. No C or NH seed does this. A single frame of joint angles and
an IMU says little about slow body speed, and 15 frames apparently say enough. Turning in place at 0.2 rad/s fails in
all nine runs, so the yaw deadband from run C is a property of the setup, not of one seed.

## A humanoid with the same discipline

The same checks transfer to MuJoCo Playground's Unitree G1 task, trained as published for 200 M steps (98 min). The
evaluation runs the policy in MJX and in CPU MuJoCo on ten fixed commands. It never falls in either, its mean speed
error is 0.120 m/s against 0.346 for standing still, and the pelvis paths of the two simulators agree to 3.4 mm after
0.5 s. Those numbers pass the preregistered thresholds, but the policy is not precise. It drifts at about 0.11 m/s when
told to stand, and its yaw-rate error on a commanded 0.5 rad/s turn is 0.40, so it turns at about a fifth of the command if it turns the right way. A pass on a threshold states what was tested,
and here the yaw rate was reported without one.

Removing the pelvis velocity from the observation (G1nv, one seed) costs the humanoid more than it cost the Go2. The speed
error rises to 0.158 m/s, past the 0.15 threshold, and the two simulators' pelvis paths part by 10.7 mm in 0.5 s against
a 5 mm limit. A test separated the causes: replaying the same actions without feedback already gives 4.1 mm (1.8 for G1),
while a 1e-6 rad nudge grows to only 1e-4 mm. The policy's own motion makes MJX and CPU MuJoCo disagree more; the
feedback loop only multiplies the gap, as it does for G1. Two failed checks, reported as failed.

## Pitfalls and checks

- **Read the batch semantics of every buffer.** Warp's `naconmax` is a budget for the whole batch, not per environment. Sized
  per environment, 63 of 64 robots fell through the floor.
- **A crash at the same step every time is a resource leak, not bad luck.** Warp's default CUDA-graph mode captured one new
  graph per brax epoch and ran out of memory at exactly 6 881 280 steps. `--graph_cache_max 2` fixes it.
- **`num_evals` in brax also sets how often every environment is reset.**
- **The deterministic export of a brax policy is tanh of the mean.** Compare it with brax's own inference at full matmul
  precision. TF32 on the GPU gave a 1e-3 difference that looked like an export bug.
- **Check the reward with a known gait before training.**
- **Sweep the commands, not only a fixed set.**

## References

- J. Schulman et al., "Proximal policy optimization algorithms", arXiv:1707.06347, 2017.
- J. Schulman et al., "High-dimensional continuous control using generalized advantage estimation", ICLR 2016.
- N. Rudin et al., "Learning to walk in minutes using massively parallel deep reinforcement learning", CoRL 2021.
- K. Zakka et al., "MuJoCo Playground", 2025 (google-deepmind/mujoco_playground f941964).
