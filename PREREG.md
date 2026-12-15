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
