# Module 16b pre-registration: PPO from scratch on the Go2

Written before any training run beyond the 3 M-step pipeline smoke (`runs/smoke_train`, 2.4 min, whose policy stands and does
not walk: 0 falls, mean speed error 0.284 m/s on the fixed commands). Its date and hash are recorded in DECISIONS.md (D5) and
in `PREREG.sha256`. Nothing below is changed after a training result exists; additions are appended in a dated section and
marked as post-registration.

## What is trained

- MDP: `go2_env.py` as of this registration (observation 48, action 12 position offsets, PD Kp 35 / Kd 0.5 held 4 ms,
  MuJoCo Playground Go1 joystick rewards and command sampler, module 16's fall test as termination). No expert, no
  imitation data, no reference gait, no phase clock.
- Physics: the repository's `modules/assets/unitree_go2/scene.xml`, unmodified, on MJX/Warp, GPU1 (DECISIONS D3).
- Algorithm: brax 0.14.2 PPO with MuJoCo Playground's Go1JoystickFlatTerrain settings (`train.py`, PPO and NET dicts),
  8192 environments, 200 M environment steps per run, seed 0.
- Runs, in order, one change at a time:
  - A: no domain randomisation.
  - B1: A + foot friction randomised per episode, U(0.2, 1.2) (covers the sweep's 0.25 to 1.0; the nominal is 0.8).
  - B2: A + trunk mass randomised per episode, added mass U(−1, +2) kg on the base (−14 % to +29 % of the 6.92 kg trunk).
  - B3: A + pushes: velocity kicks of U(0, 1.5) m/s in a random horizontal direction, every U(1, 3) s (P's pert_config
    shape; kick sizes are my choice).
  - B: A + friction + mass + pushes together (the deployment candidate).

## Evaluation (all on CPU MuJoCo, repository scene.xml, through module 16's harness: `evaluate.py`)

The policy evaluated is the run's `final.pkl` (last parameters), never a best-of-run checkpoint. Deterministic action
(tanh of the mean), no observation noise.

| Id | Check | Acceptance | Source of the threshold |
|---|---|---|---|
| P1 | falls on module 16's 10 fixed commands (`EVAL_CMDS`, 4 s each, settled-stand start, rate-limited command) | 0 of 10 | brief |
| P2 | mean speed error over the 10 fixed commands (module 16 `summarise.exy_mean`) | ≤ 0.033 m/s (2 × module 09's 0.016446 m/s, rounded up at the 4th decimal) | brief |
| P3 | falls in module 16's friction sweep (μ ∈ {0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0} × 3 commands × 3 s, 21 runs) | 0 of 21 | brief |
| P4 | sim-to-sim: P1 to P3 are measured in CPU MuJoCo (float64, repo scene.xml, module 16's 4 ms torque hold) on a policy trained only in MJX/Warp (float32); in addition the same policy from the same start in both simulators (`smoke/smoke_sim2sim_trace.py`, commands (0.5, 0, 0), (0, 0.25, 0), (0, 0, 0.8)) stays within 2 mm base position and 0.02 rad joint angle for the first 0.5 s | all three commands | step 1c tolerances |

Success for the module = one policy passes P1, P2, P3 and P4. A run that passes some and misses others is reported row by
row. A policy that never walks is an acceptable answer ("zero is an acceptable answer").

Reported without threshold (secondary, decided before the run): max speed error and max yaw-rate error on the fixed
commands; falls on module 16's 10 random command profiles; push recovery (lateral kicks 3 to 15 N s while walking at
0.5 m/s); base height while standing (DECISIONS D2 reversal condition: error > 1 cm); joint torques and mechanical power;
foot contact pattern; the same numbers for module 09, DAgger and CEM from module 16's `results.json` (same harness, same
commands); the sim-to-sim trace over 2 s.

## Compute budget and kill conditions

- Budget: 3.0 GPU-hours on GPU1 for runs A, B1, B2, B3 and B together, counted as wall time of every process that holds
  GPU1 (training, evaluation exports, rendering on GPU), from this registration on. Ledger: `GPU_LEDGER.md`. The
  pre-registration smoke work (benchmarks, smoke tests, smoke training) is listed there separately.
- Extending the budget, adding a run, or changing any MDP or PPO setting for a rerun requires a DECISIONS.md entry with the
  reason before the GPU time is spent. Reruns after a change are labelled (A2, A3, …) and every run is reported.
- Kill a run when: K1 the eval episode length is below 200 steps (4 s) at 50 % of its steps; K2 any metric is NaN, or the
  training log contains a Warp "overflow" warning (investigate before continuing); K3 measured throughput after the first
  eval is below 30 000 env steps/s (re-plan the budget first).
- Stop the phase when the budget is spent without a policy that passes P1 to P4; report the best run against the table.

## Known answers the evaluation must reproduce first (smoke, already measured)

- module 09 through `evaluate.py` in this process: mean speed error 0.016446 m/s (module 16 `results.json` `m09_eval`:
  0.016446061797238665; measured 0.016446061797238447).
- numpy policy against brax inference: ≤ 1e-5 (5.7e-7 measured at `highest` matmul precision).
- GPU env against CPU adapter, same policy, 2 s closed loop: 0.0023 mm (smoke policy).

## Addendum 1 (post-registration, written 2026-12-15T07:55:41Z machine time, before any extension run): turning, backward, lateral

Added after A3's results existed; it changes nothing above. The policy is A3's final.pkl (and B's, when it exists), on CPU
MuJoCo through module 16's rollout, with a 4 s rate-limited command and the mean over the last 2 s.

- E1 forward and backward: v_x from -1.0 to 1.5 m/s in steps of 0.1 (v_y = w_z = 0).
- E2 lateral: v_y from -0.8 to 0.8 m/s in steps of 0.1.
- E3 turning in place: w_z from -1.2 to 1.2 rad/s in steps of 0.2.
- E4 turning while walking: v_x in {0.3, 0.6, 0.9} x w_z in {-1.0, -0.5, 0.5, 1.0}, 8 s each; the xy path is drawn, and the
  measured turn radius v/w is compared with the commanded one.
- Usable range, defined now: the commands, contiguous around 0, where the robot does not fall and the steady error is at
  most max(0.05, 0.2 |command|) (m/s or rad/s). Reported per axis, with no pass/fail threshold: the training ranges are
  1.5, 0.8, 1.2 (P's sampler), so the expected answer is "usable over most of each training range".

## Addendum 2 (written 2026-12-15T08:34:11Z machine time, before B1's 114.7 M checkpoint exists): DR ablation comparison

Comparison at matched training (the 114 688 000-step checkpoint of A3, B, B1 friction, B2 mass, B3 kicks; seed 0 each, one
seed, so differences below the A3-vs-B spread are not claimed). All on CPU MuJoCo, repo scene, module 16 harness
(`ablate.py`):
- fixed commands: falls, mean speed error (the P1/P2 statistics);
- friction sweep: falls, mean speed error per μ;
- push threshold: largest lateral impulse (10 to 60 N s, step 5, both directions, at 0.5 m/s) below which none fall;
- base mass +2 kg, −1 kg (training range ends) and +4 kg (outside): falls and mean speed error on (0.5,0,0), (0,0.25,0),
  (0,0,0.8).
Expectation, written now: each single DR helps the test that matches it (B1 the sweep, B2 the mass test, B3 the pushes)
relative to A3, and B, which has all three, has the highest push threshold. No pass/fail threshold.

## Addendum 3 (written 2026-12-15T11:44:25Z machine time, before run C starts): run C

Run C = A3's reward + a second tracking kernel (`tracking_lin_vel_fine` 1.0, `tracking_ang_vel_fine` 0.5, σ_f 0.01;
DECISIONS D14, chosen by a rule written before its check) + friction DR [0.2, 1.2] + kick DR (1.5 m/s, every 1 to 3 s). No mass
DR. Config `smoke/C_env.json`; 200 M steps, 8192 envs, num_evals 10, graph cache 2, seed 0. The final parameters are
evaluated; budget 0.7 GPU-h (D14), kill conditions K1 to K3 as above.

Success, all on CPU MuJoCo with the repo scene, as for P1 to P4:
- C-P1 to C-P4: P1 to P4 with the registered thresholds (0 falls, mean speed error ≤ 0.033 m/s, 0 sweep falls, traces ≤ 2 mm
  and 0.02 rad).
- C-D: no deadband. Every command of addendum 1's grids with |command| ≥ 0.1 m/s (E1, E2) or ≥ 0.2 rad/s (E3) has no fall and
  steady error ≤ max(0.05, 0.2 |command|). Equivalently, addendum 1's usable range covers each full grid.
Reported, with no threshold: push threshold (addendum 2's test), fixed-command error per command, yaw-rate error.

## Addendum 4 (written 2026-12-15T12:31:47Z machine time, before run D starts): run D

Run D = run C's configuration plus `cmd_p_turn_in_place` 0.15 (DECISIONS D15), config `smoke/D_env.json`; same schedule and
seed as C, final parameters evaluated, budget 0.7 GPU-h inside D14's 5.3, kill conditions K1 to K3.
Success: D-P1 to D-P4 (P1 to P4, registered thresholds) and D-D (C-D's criterion, unchanged).

## Addendum 5 (written 2026-12-15T13:43:05Z machine time, before run Cd starts or any learning-dynamics result is seen): learning dynamics

**Run Cd** (DECISIONS D16) is C's configuration and seed with `--num_evals 91` and `num_resets_per_eval` 1.
- Hand-computed known answer: one epoch is 14 × 163 840 = 2 293 760 environment steps. Checkpoint k is at k × 2 293 760
  (k = 0 … 90), and the final checkpoint is at 206 438 400, as in C.
- Reproducibility is reported, not thresholded: max |Δparam| between Cd's and C's checkpoint at 22 937 600 and at the
  final checkpoint. Cd's final policy is evaluated with P1 to P4 and C-D, at the registered thresholds.

**Evaluation battery**, the same for every checkpoint, in CPU MuJoCo with the repository scene and deterministic actions:
- B1 course, 26 s with no reset: stand 2 s; vx 0.5 m/s for 4 s; vx 1.0 for 4 s; wz 0.8 rad/s for 3 s; vy 0.4 m/s for
  3 s; vx −0.5 for 3 s; vx 0.5 with wz 0.5 for 4 s; stand 3 s. A fall ends the episode: base height below 0.15 m, or
  roll or pitch above 60°.
- B2 pushes: lateral impulses of 10, 20, 30, 40 and 50 N s while walking at 0.5 m/s, each from a fresh start.
- B3 command grid: vx −1.0 to 1.5 in steps of 0.25, vy ±0.4 and ±0.8, wz ±0.4 and ±1.2, each held for 6 s.
- B4 unseen terrain (the policy is blind and trained on flat ground): random height fields with RMS heights 1, 2, 3 and
  4 cm; slopes of 5, 10 and 15° up and down; a single step of 3, 6 and 9 cm. Each at vx 0.5 m/s, 5 seeds per
  setting, measuring fall rate and distance made good.
- B5 friction μ 0.25, 0.5 and 1.0 on the B1 course.

**Measured on every rollout:** falls and time to fall, base height, roll and pitch, velocity tracking, the footfall
pattern from foot-floor contacts, normal contact forces, foot slip speed in stance, swing foot clearance, joint angles,
actions, torques, power, and contacts of any body other than the feet.

**Checkpoints for the side-by-side figures and videos**, fixed now: k = 0, 1, 2, 3, 5, 8, 13, 20, 45 and 90. The time-lapse
and the emergence timeline use all 91 checkpoints.

**Failures:** every fall in the battery is listed. Videos of failures follow this rule: for each test, the earliest and the
latest checkpoint at which it fails.

**Exploit indicators**, reported wherever observed, with no cherry-picking:
- standing still under a non-zero command (speed below 20 % of the command while upright);
- body parts other than the feet touching the ground (knees, base);
- foot slip during stance above 0.1 m/s;
- action saturation;
- high-frequency chatter: action power above 10 Hz.

**Smoke tests**, with known answers from independent sources:
- standing, Σ normal contact force / g = total model mass within 2 %;
- base velocity from qvel against the finite difference of position, within 1e-3 m/s;
- terrain, mj_ray heights against the generated height field, within 1 mm;
- frames = duration × fps.

## Addendum 6 (written 2026-12-15T14:21:23Z machine time, before any of these runs starts): seeds and observation variants

Runs (DECISIONS D17), each with C's configuration, schedule and budget per run, evaluated on its final parameters:
- `C_s1`, `C_s2`: seeds 1 and 2
- `N_s0`, `N_s1`, `N_s2`: `obs_linvel` false (`smoke/N_env.json`)
- `NH_s0`, `NH_s1`, `NH_s2`: `obs_linvel` false and `obs_history` 15 (`smoke/NH_env.json`)

**Per run:** P1 to P4 at the registered thresholds, the deadband criterion of addendum 3, and the evaluation battery of
addendum 5 on the final checkpoint.

**Across seeds:** for C, N and NH, mean, sample standard deviation and range over the three seeds of P2 (mean speed error),
the largest push survived and the terrain survival rate. With three seeds, no significance test is claimed. C's result is
called seed-robust if all three seeds pass P1 to P4.

**Comparisons, fixed now:**
- H1: removing base velocity raises P2. Effect = mean(N) − mean(C), reported together with whether the seed ranges
  overlap
- H2: history recovers part of it: mean(NH) < mean(N), with the same reporting
- Determinism: max |Δparam| between Cd and C at the same steps, and Cd's P2 against C's

**Exploratory, named now so it is not chosen after seeing results:** can a linear model recover body velocity from 0.3 s
of proprioception, and are its error bars calibrated? Ridge regression from the 15-frame NH observation (without the
command) to body vx, vy, fitted on CPU rollouts of NH_s0's battery course and tested on held-out rollouts (the grid). We
report RMSE, and the calibration of a Bayesian linear-regression variance: the mean of z² = e² / σ² should be about 1
when calibrated.

## Addendum 7 (written 2026-12-15T15:18:48Z machine time, before any full G1 run): the humanoid study (DECISIONS D20)

Runs: `G1` (Playground's G1JoystickFlatTerrain as published, seed 0) and `G1nv` (the same without pelvis linear
velocity in the policy observation, seed 0). Each is evaluated with `humanoid/evaluate_g1.py` on its final parameters:
deterministic policy, no observation noise, no pushes, ten fixed commands of 10 s each, scored over 2 to 10 s.

Baseline for the thresholds, by hand: a policy that stands still has mean speed error 0.346 m/s and mean yaw-rate error
0.15 rad/s over the ten commands.
- G1-P1: 0 of 10 falls in MJX (the training simulator)
- G1-P2: MJX mean speed error ≤ 0.15 m/s, under half the standing baseline
- G1-P3: at most 1 of 10 falls in CPU MuJoCo 3.4 (float64), the same model with Playground's observation code
- G1-P4: pelvis position, MJX against CPU, within 5 mm over the first 0.5 s at command (0.5, 0, 0)
- H4 (reported, no threshold): G1nv minus G1 in MJX mean speed error, and in CPU falls. With one seed each, no
  significance is claimed

The evaluation's own smoke (before the full runs): the observation built on CPU from the reset state equals the MJX reset
observation within 1e-5, and P4's trace runs on the G1 smoke checkpoint.
