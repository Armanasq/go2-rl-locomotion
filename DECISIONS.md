# Module 16b decisions (newest first)

Each entry: decision, options, measured evidence, choice, why, what would reverse it. Times are this machine's
`date -u` (tts), which runs 48 min 21 s behind real UTC (measured 2026-12-15 against an HTTPS `Date` header:
machine 05:10:56Z, header 05:59:17 GMT). Real UTC = machine + 0:48:21.

## D28. G1nv starts on a near-idle shared GPU1, by Arman (machine 16:47Z, 16 Dec)

- Evidence: at 16:46Z GPU1 showed 0% use and one process from another project (explore/e47_fewshot_calib.py, 684 MiB).
  D25's queue waits for GPU1 to have no process at all, so it would have kept waiting.
- Choice: Arman said to start. `SKIP_WAIT=1 scripts/queue_G1nv.sh` skips the wait; its log line "GPU1 free for 10 min"
  is therefore wrong for this start. Same 6.0 h cap and evaluation as D26.
- Reverse if: the training speed projects past the cap (G1 alone took 97.8 min for 200 M steps).

## D27. G1nv smoke S3 waived for XLA's compile-time alarm, by Arman (machine 15:24Z, 16 Dec)

- Evidence: S1 PASS (policy inputs 103 → 100; G1nv 'state' equals G1's without its first 3 numbers, max difference 0).
  S2 PASS (E1 policy observation 0.0, E2 3.5e-4 m/s, E3 complete). S3 FAIL as written: the training smoke log has 2 lines
  from XLA's slow_operation_alarm (compiling jit_generate_eval_unroll took 2 min 31 s), besides the known MJX overflow.
  The same 2 lines are in G1 smoke 2 (shared GPU1) and absent from the full G1 run (GPU1 alone), which passed G1-P1 to P4.
- Choice: Arman waived S3 for this alarm only. Any other new warning still counts against the G1nv run.
- Risk recorded now: the smoke checkpoint's MJX-against-CPU pelvis trace is 7.0 mm at 0.5 s (G1's smoke: 1.7 mm). E3
  only requires a finite number, but G1-P4 requires ≤ 5 mm on the final policy.

## D26. G1nv after all, with its own budget line (machine 14:36Z, 16 Dec)

- Evidence: alone on GPU1, G1 trained 200 M steps in 97.8 min and was evaluated in 39 min (1.64 + 0.65 GPU-h, ledger).
  D21 dropped G1nv on the shared-GPU smoke rate (5.9 h per run) and named the reversal: Arman asks for G1nv.
- Choice: Arman asked for G1nv. Budget line: 3.0 GPU-h, so 18.5 → 21.5 GPU-h in total. The same 6.0 h cap, configuration
  (Playground's G1 joystick, seed 0, 200 M steps), start rule (GPU1 free of other compute processes for 10 checks, D25)
  and addendum 7 evaluation. H4 (G1nv minus G1: MJX mean speed error and CPU falls) is then reported, one seed each,
  no significance claimed.
- Smoke first (G1nv has never run). Criteria, written before the smoke:
  - S1, shape accounting: the first policy layer of the G1nv smoke checkpoint has 3 fewer inputs than G1's final.pkl,
    and the G1nv 'state' observation equals G1's 'state' without its first 3 numbers, exactly, at the same reset key
  - S2: addendum 7's evaluation smoke on the G1nv smoke checkpoint: E1 on the policy observation ≤ 1e-5, E2 and E3 PASS
    (D23's waiver covers only the critic-only observation)
  - S3: no warning in the smoke logs other than the known MJX cast overflow
- Reverse if: the smoke fails; then G1nv does not start until the cause is found by a test.

## D25. G1 stopped on the shared GPU1; rerun when GPU1 is free (machine 20:24Z)

- Evidence: G1 on the shared GPU1 (D24) reached 10 649 600 steps in 19.3 min (first evaluation at 6.2 min). Its own ETA
  was 343.7 min more, about 363 min in all, against the 6.0 h (360 min) cap. D24's reversal condition was met.
- Options: (a) run on and evaluate the last checkpoint at the cap; (b) stop now and rerun when GPU1 is free; (c) raise
  the cap.
- Choice: (b), Arman's decision. G1 was stopped at 20:23:59Z (wrapper first, so no false failure row). The partial run
  is kept as `humanoid/runs/G1_stopped1` and `humanoid/runs_G1_stopped1_train.log`. `scripts/queue_G1_rerun.sh` (tmux
  run-go2-g1r) starts G1 again once GPU1 has run no other compute process for 10 checks in a row, 60 s apart. The
  6.0 h cap, configuration and evaluation are unchanged.
- Reverse if: GPU1 stays busy with other work for long. Then Arman decides between a shared run and waiting.

## D24. G1 starts on a shared GPU1 (machine 19:58Z)

- Evidence: at about 19:36Z a job from another project (attitude-inductive-bias, `aib.train --kind bb --seed 1`, PID 1511122,
  2.9 GB) started on GPU1. GPU1 then held 9.2 of 12.2 GB, and NH_s2 slowed from about 1.1 M to about 0.98 M steps/s.
- Options: (a) start G1 when the D17 queue ends, sharing GPU1; (b) hold G1 until GPU1 is free.
- Choice: (a), Arman's decision. D21 assumed G1 alone, so G1's rate and GPU-hours are measured on a shared GPU. The 6.0 h
  cap is unchanged.
- Reverse if: G1 fails with an out-of-memory error, or its rate projects past the 6.0 h cap before 200 M steps. Then hold
  G1 until GPU1 is free and ask Arman.

## D23. G1 evaluation smoke: E1 waived for the critic-only observation, by Arman's delegation (machine 16:22Z)

- Result: the evaluation smoke (`humanoid/smoke_evaluate_g1.py`, criteria written before the run) gave E2 PASS (velocimeter
  against finite difference, 2.4e-4 m/s, limit 0.01), E3 PASS (output complete; MJX against CPU pelvis trace 1.73 mm over
  0.5 s, P4's limit 5 mm), and E1 FAIL. At the reset state the policy observation (`state`) agrees to 3.0e-8, but the
  critic's `privileged_state` differs by 0.589, against the registered 1e-5 for "the observation".
- Cause, found by test (`humanoid/diag_reset_qacc.py`, prediction written first): only the accelerometer differs
  (`humanoid/diag_reset_obs.py`), because qacc differs. Playground's model runs Newton for 3 iterations, and at reset there
  is no warm start. MJX and the C library stop at different unconverged solutions: qacc differs by 139.7 (largest
  |qacc| 446). With 200 iterations both converge (the C solver in 9) and agree to 7.96e-3, relative 1.8e-5.
- Who decides: under the smoke rule only Arman waives a failed check. Arman delegated this decision on 15 Dec ("you should
  find the best answer to those question and decide it by your own").
- Options: (a) keep G1 stopped; (b) waive E1 for `privileged_state` only, keep it for `state`; (c) change the evaluation
  so the check passes, for example by copying MJX's qacc into the CPU state or raising the solver iterations.
- Choice: (b). The policy never reads `privileged_state`; only the critic does in training, and the evaluation does not use
  it. The quantity that differs is a property of Playground's solver setting, not of this evaluation, and the cause is
  shown. (c) would change what is compared after a failure, which the smoke rule forbids. (a) would drop the humanoid
  work for a value that does not enter the test.
- Recorded without editing the result: `smoke_evaluate_g1.json` keeps `pass_: false` and gains
  `pass_with_D23_waiver`, which requires E1 on `state`, E2 and E3. The G1 queue reads that flag.
- Reverse if: any registered G1 measure (G1-P1 to G1-P4) reads `privileged_state`, or the policy-observation difference
  exceeds 1e-5 on the full run's checkpoint.

## D22. Battery traces stay out of git (machine 15:52Z)

- Evidence: the files to commit total 607 MB. Of that, 387 MB is the 166 battery trace files (`runs/*/battery/*/B*.npz`, 250 Hz
  rollouts). The repository is 108 MB before this commit.
- Options: (a) commit everything; (b) commit the battery summaries (`summary.json`, which every figure's numbers come from) and
  the checkpoint exports (`ckpt_*.npz`), and regenerate the traces with `dynamics/battery.py`; (c) Git LFS.
- Choice: (b). The battery runs on CPU MuJoCo from the committed exports, so the traces can be rebuilt. LFS would add a
  quota and a tool that readers need. Figures drawn from traces (footfall, joints, forces) stay committed as images.
- Reverse if: a reader cannot regenerate a trace from a committed export. Then commit the traces of the checkpoints the
  figures use.

## D21. G1 alone, no G1nv: D20's reversal condition is met (machine 15:46Z)

- Evidence: G1 training smoke 2, 10 M steps, measured 9,355 steps/s at 5.08 M steps (`runs_G1_smoke2.log`, 15:44:58).
  At that rate a 200 M-step run takes 200e6 / 9,355 = 21,379 s = 5.9 h.
- D20 said: reverse if the smoke rate puts one 200 M run above 3 GPU-h, and then run G1 alone, without G1nv.
  5.9 h is above 3 h.
- Options: (a) apply the rule as written; (b) remeasure the rate with GPU1 free and decide again. The smoke shared GPU1
  with Go2 training (N_s0, then C_s1), so the unshared rate is higher.
- Choice: (a). The rule names the smoke rate and the rate is measured. Re-measuring after the condition fired would move
  a registered line after the result, the D2 mistake this study already reports. The humanoid no-velocity comparison (H4
  in addendum 7) is not run. The Go2 runs N and NH (D17) still address the no-velocity question, with three seeds each.
- Budget: G1 alone, 200 M steps, Playground's configuration, seed 0, started after the D17 queue. Extension of 6.0 GPU-h
  (the shared-rate bound, rounded up) on top of D17's 12.5, so 18.5 in total. A G1 run that has not finished at 6.0 h is
  stopped and its last checkpoint evaluated and reported as such.
- Evaluation: addendum 7's G1-P1 to G1-P4 on the final policy, after the evaluation smoke passes.
- Reverse if: Arman asks for G1nv; it would need its own budget line.

## D20. A humanoid study on MuJoCo Playground's G1 task (machine 14:49Z)

- Gap (assessment, 15 Dec): no humanoid or whole-body RL. Option A: build a G1 environment here from the Menagerie model,
  with reward design and tests like go2_env. Option B: train Playground's G1 joystick task as published, and add this
  study's own evaluation and one controlled change. Option C: no humanoid work.
- Evidence:
  - Playground 1.x needs torch, CUDA 13 wheels and a different warp-lang (pip dry run), so it is not installed.
  - Playground 0.1.0 is pure JAX, but it calls the MJX 3.x API and breaks on MuJoCo 4.1 (make_data's nconmax).
  - A separate venv, `.venv-hum` (MuJoCo/MJX 3.4.0, brax 0.13.0, JAX 0.8.3; `humanoid_requirements.lock`), runs it.
    `.venv-rl` is untouched.
  - G1 model: Menagerie `unitree_g1` only, sparse-fetched at Playground's pinned commit 1b86ece5 (38 MB).
  - Smoke (`humanoid/smoke_g1_env.py`, H1 to H4): PASS.
    - Compiled mass 33.341142 kg equals the XML sum read with ElementTree; 29 actuators equal the action size.
    - 3,200 random-action steps are finite.
    - The overflow warning was traced to MJX 3.4 `collision_convex.py:717`, where float64 max is cast to float32 at trace
      time. No infinite contact distance occurred at run time.
- Choice: B. Option A would duplicate months of tuning that Playground already did and published; B gives a working
  humanoid policy in this study's budget. The page and README must say that the environment, reward and PPO settings
  are Playground's. This study's own parts:
  - an independent evaluation;
  - the no-base-velocity variant (`--no_linvel`, the same question as N for the Go2);
  - the reproduction itself, on a different MuJoCo version than Playground's release used.
- Runs: G1 (Playground default, seed 0), then G1nv (no pelvis linear velocity, seed 0). Order after the D17 queue.
- Budget: training smoke only, 0.1 GPU-h, inside D17's 12.5. The full-run budget is set from the smoke's measured rate and
  recorded as a further extension before the runs start.
- Reverse if: the smoke rate puts one 200 M run above 3 GPU-h. Then G1 alone, no G1nv.

## D19. Changes to the registered code files since PREREG (machine 15:49Z)

PREREG.sha256 holds the hashes of five code files at registration (05:55Z). None of the five matches now. Per file: where
the registered version is kept, what changed, the decision that made each change, and the test that shows the default
behaviour did not change.

| File | Registered version kept? | Changes since registration, with their decisions | Evidence the defaults are unchanged |
|---|---|---|---|
| go2_env.py | yes: `smoke/go2_env_at_prereg.py` (hash equals PREREG.sha256) | Warp graph options and memory accounting (D7); domain randomisation, off by default (D5, D11); C's second tracking kernel, friction and kick options (D14); turn-in-place oversampling (D15); `obs_linvel` and `obs_history` (D17). 87 diff lines | `smoke/smoke_step4_dr_d0hlo.py`: with every option at its default, the jitted reset and step lower to the same StableHLO text as the registered file, and a changed option gives different text (negative control). Last run 14:50Z, after the D17 edit: PASS |
| go2_model.py | yes: `~/go2-nav-sim/modules/m16b_rl/go2_model.py` | One import path: the model is found through `paths.py` after the move to its own repository | Model loading only. The compiled mass, 15.206475 kg, is unchanged (battery smoke S1) |
| policy_np.py | yes: first commit 6e263b9 | float32 export option (step 10); `obs_linvel` and `obs_history` in the export, `NumpyPolicy.obs` and `reset_obs` (D17) | Exports without the new keys load with the old defaults. float32 against float64: difference 0.0 on C's final policy. `test_m16b.py`: the CPU observation equals the GPU environment's to 1e-5 on every recorded trace |
| train.py | no | Memory accounting and `--graph_cache_max` (D7); `--env` JSON options, seeds and checkpoint options (D14, D16, D17) | No byte-level check is possible. The PPO block that train.py writes to each run's `config.json` is identical to run A's (trained at registration) for A, A2, A3, B, B1 to B3, C, D, N_s0 and C_s1. Cd differs only in `num_resets_per_eval` (10 to 1, D16) |
| evaluate.py | no | Between registration and the 07:50Z copy kept in go2-nav-sim: unknown, no decision records one. From that copy to now: only the module import paths after the move to this repository (7 diff lines) | No byte-level check is possible. The known answer (module 09's controller through evaluate.py, 0.016446 m/s from module 16's own `results.json`) is reproduced to 2.2e-16 in the latest `results.json` |

- Why two registered versions are lost: the repository's first commit (12:39Z) came 6.7 h after registration. train.py
  and evaluate.py had been edited in place before it, and no copy was kept. A copy of each registered file should have been
  taken at 05:55Z.
- Choice: report the gap and do not rebuild the lost files from memory. Rebuilt files would not match the hashes and
  would only look like evidence.
- Reverse if: a copy matching either hash is found. Then its diff replaces that table row.

## D18. Defects and wrong statements found while the website pages were checked (machine 14:31Z)

The six page agents checked every number they wrote against files and code. They found the following. Each was confirmed by
me with a test or by reading the code before anything changed.

- **Battery B5 never changed friction.** battery.py set the floor's friction; the feet have priority 1 in go2.xml, so the
  contact used μ 0.8 every time. Test: foot contacts read 0.8 with the floor at 0.25 and 0.25 with the feet at 0.25. Fix: B5
  sets the foot friction, as module 16 does; smoke_battery S6 checks the contact friction (PASS). All 73 checkpoints rerun
  for B5. Final A3, B, C, D: no falls at μ 0.25, 0.5, 1.0.
- **The five slope seeds were one run.** terrain.py's slope had no seed term. Fix: the foot of the slope moves with the seed
  as the step edge does (TERRAIN_VERSION 2); smoke_terrain_seeds T1 to T3 (distinct fields, two hand values) PASS. B4 rerun
  for all checkpoints. The prereg's "5 seeds each" is kept; only the defect is fixed.
- **brax's advantage is not textbook GAE** (formulation check, confirmed in brax 0.14.2 `compute_gae`): the policy loss gets
  δ_t + γÂ_{t+1} = 1.053 Â_t − 0.053 δ_t at λ 0.95. README corrected. Nothing is retrained; every run uses the same code.
- **REPORT step 2 described the critic input wrongly** (world angular velocity; the code has base height). Corrected.
- **DR draws are not renewed after a fall.** μ and Δm are drawn in reset(). After a fall, brax's auto-reset restores the
  stored first state, so the env keeps its draw. New draws come only when brax calls reset: with 10 resets per evaluation,
  once per epoch, every 14 training steps × 20-step unroll = 280 control steps per env. Recorded as a limitation and not
  changed, because changing it would alter B, B1 and B2.
- **brax's training evaluation samples actions** (deterministic_eval false). The training curves are of the stochastic
  policy; every CPU evaluation uses the mean action. Recorded on the site next to the curves.
- **D16's sentence about 22.9 M was wrong** as written (see the correction inline).
- **D2's reversal condition is met as written.** C and D stand 10.2 and 12.0 mm above the keyframe, past 1 cm. D2 was about the
  PD gains failing to hold the body up (35.6 mm sag with plain PD); the policies hold it higher, not lower. Choice: not
  reversed, because the cause D2 guarded against is absent; listed for Arman as a condition met by its letter.
- **Push thresholds depend on the protocol**: the battery's push (at 2 s into a 0.5 m/s walk, both directions) gives 10 N s
  less than evaluate.py's for B and D. Both are reported with their protocol; neither replaces the other.
- **GPU ledger gaps**: rendering on GPU1 (videos, stills) was not timed; PREREG counts it. Added as an estimated row from
  file timestamps, marked as an estimate.
- **Registered code hashes**: go2_model.py, evaluate.py, policy_np.py, go2_env.py and train.py no longer match their
  PREREG hashes. The changes are listed in D19 from the git history, so nothing that was registered changes silently.
- Reverse if: none of these is a choice between options except D2's; D2 reverses if Arman reads its condition literally.

## D17. Seeds, and policies without base velocity (machine 14:21Z)

- Request (Arman, 15 Dec): close the gaps an assessment of the work named. Each run has one seed, and it is tested only in
  simulation. Deployed policies in the target lab's code observe no base velocity, which is where calibrated state
  estimation matters. No humanoid or whole-body work.
- What training can address now:
  1. **Seeds.** C with seeds 1 and 2 (`C_s1`, `C_s2`). With seed 0 that is three seeds for the headline configuration.
     Cd, a second run of seed 0, shows how far GPU run-to-run nondeterminism moves training. [A correction made after Cd
     finished said the reset schedules differ. That correction was wrong. In brax 0.14.2 `ppo/train.py` lines 806 to 823,
     both C (9 × 10 epochs) and Cd (90 × 1) reset after every epoch, with the same key splits. The schedule and the keys
     are the same. The one known difference is the GPU's run-to-run nondeterminism (D6: 4.4e-4 m after 100 steps); no
     test shows it is the only one.] Measured: identical step-0 parameters, and
     relative parameter distance 0.40 at 22.9 M and 0.97 at the end (`runs/Cd/compare_C.json`).
  2. **No base velocity.** `N` is C with the base linear velocity removed from the policy observation (45 numbers, not
     48; the critic keeps it). On hardware this number needs an estimator, and noisy or biased estimates are a known
     source of tracking error. Three seeds.
  3. **No base velocity, with history.** `NH` is N with the last 15 frames stacked (0.3 s, about one stride at C's
     3.0 Hz), so the policy can infer velocity from leg kinematics over a stride. Three seeds.
  - Hardware is out of reach here. A humanoid study is a separate decision (D18), after a feasibility check that touches
    neither this environment nor its venv.
- Implementation: `obs_linvel` and `obs_history` in go2_env.py, matched in policy_np (`NumpyPolicy.obs`).
  - Defaults are unchanged. The battery smoke JSON for C is bit-identical before and after, and the HLO test is rerun
    before the queue starts.
  - Unit test: sizes 45 and 135, newest frame first, zeros before the first step, critic input unchanged.
- Budget: 8 runs × about 0.67 GPU-h plus checks is about 5.8 GPU-h. **Budget extended from 6.5 to 12.5 GPU-h**, recorded
  here before spending.
- Order, so that a partial queue stays balanced: N_s0, C_s1, NH_s0, C_s2, N_s1, NH_s1, N_s2, NH_s2.
- Reverse if: a smoke run shows the MJX and CPU observations of N or NH disagree, or if N cannot stand. Then the variant is
  reported as is and not given more seeds.

## D16. A rerun of C with a checkpoint every epoch, to document how walking emerges (machine 13:43Z)

- New request (Arman, 15 Dec): show how locomotion emerges during training, from random initialisation to the final policy.
- Measured gap: C has 10 checkpoints, 22.9 M steps apart. C's checkpoint at 22.9 M already walks (step 4 video) [corrected in D18: the step 4 video has no 22.9 M checkpoint; on the battery course the 22.9 M checkpoint trots at 0.5 m/s with 0.12 m/s error and is irregular at 1.0 m/s with 0.67 m/s error], so the
  emergence of the gait falls between its first two checkpoints and cannot be shown from them.
- Options:
  1. Use the existing 10 checkpoints per run. Cheap, but misses the emergence.
  2. Rerun C with `--num_evals 91 --ppo '{"num_resets_per_eval": 1}'`. brax then saves after every epoch.
  3. Change the epoch length to save more often. That changes the training itself (D8), so no.
- Evidence that option 2 changes only the checkpoint spacing:
  - In brax `ppo/train.py` (lines 374 to 380, 806 to 835), an epoch is ceil(T / ((num_evals − 1) × 163 840 × max(resets, 1)))
    training steps. That gives 14 for C (9 × 10) and 14 for this rerun (90 × 1).
  - All environments are reset after every epoch in both.
  - The training keys are split in the same order. Evaluation uses its own key.
  So the trajectory of parameters is the same algorithm, step for step. Whether it is bitwise the same depends on GPU
  determinism, which is tested: the checkpoint at 22 937 600 is compared with C's.
- Choice: option 2, run `Cd`. The cost is about 1.0 GPU-h: C's 0.67 plus 90 evaluations of about 11.5 s each.
  **Budget extended from 5.3 to 6.5 GPU-h**, recorded here before spending. The rest of the work is CPU evaluation and EGL
  rendering.
- Reverse if: the smoke shows checkpoint steps that are not multiples of 2 293 760 (the hand value), or a run time well
  above the estimate.

## D15. Run C fails C-D on slow turns in place; cause found by test; run D oversamples turning in place (machine 12:31Z)

- Measured: C passes C-P1 to C-P4 (mean speed error 0.0120 m/s, below module 09's 0.0164) and has no linear deadband
  (vx −1.0 to 1.5, vy ±0.8 all within the band). **C-D FAIL** on yaw: in place, 0.2 → 0.078, −0.2 → −0.069, 0.4 → 0.270,
  −0.4 → −0.309 rad/s. Threshold unchanged.
- Cause, by three tests:
  1. Reward, gait held fixed on C's policy and reward: exact slow turning beats C's undershoot by +0.28 (0.2 rad/s) and
     +0.30 (0.4 rad/s) per step. The reward is not the cause.
  2. The same commands while walking at 0.5 m/s are tracked: 0.173 / 0.368 / −0.196 / −0.396, all in the band. The gap is
     specific to turning in place.
  3. Frequency under P's sampler (Monte Carlo, 2 M draws): slow turns in place (0 < |wz| ≤ 0.4, vx = vy = 0) are 1.26 % of
     commands, against 15.0 % for slow yaw while walking. The gap is in the training distribution.
- Choice: run D = C with `cmd_p_turn_in_place` = 0.15. A resampled command is a turn in place (0, 0, U(−1.2, 1.2)) with
  probability 0.15, so slow turns in place go from 1.3 % to about 6 %. No reward change.
  - Unit test: in-place fraction 0.16575 against the hand value 0.16594.
  - The default env is unchanged (HLO test).
- Budget: 4.32 GPU-h used of 5.3 (D14). Run D, about 0.7 h with checks, fits inside it; no further extension.
- Reverse if: D fails C-D in place too. Then coverage is not the whole cause, and it is reported as such.
- **Outcome:** D passes D-P1 to D-P4 (0.0118 m/s). **D-D FAIL.**
  - Turning in place at ±0.4 rad/s is now in the band (0.331, −0.380).
  - At ±0.2 rad/s it is not (0.057, −0.129).
  So coverage was part of the cause, not all of it. The rest is not found: untested hypothesis, gyro observation noise
  (±0.2 rad/s) as large as the command. No budget is left for another run (5.08 of 5.3 GPU-h). D also has a larger yaw-rate
  error on the fixed commands (0.068 against C's 0.030); C and D are both reported, and neither dominates.

## D14. Run C: a narrow second tracking kernel, friction and kick DR; selection rule written before the check (machine 11:32Z)

- Problem: A3 and B have a deadband (no motion below about 0.15 m/s) and undershoot by about 4 %; B misses P2 (D12).
- Correction to my step 7 explanation: "σ = 0.25 is too tolerant" compared module 09's gait with A3's, which mixes gait
  cost with tracking error. Holding A3's gait fixed (command it higher so that it walks at the target) gives, at
  σ = 0.25, exact tracking against undershoot within ±0.013 per step at 0.1 to 0.5 m/s. The reward is flat, so there is no
  gradient toward the command, and at 0.1 m/s standing edges it. σ = 0.1 fixes 0.1 and 0.2 m/s (+0.02) but is still flat
  at 0.5 m/s. A narrow kernel alone starves early learning (a 1 m/s error gives exp(−40)).
- Options: (a) narrow σ for the one kernel; (b) keep A3's broad kernel and add a narrow one,
  `tracking_lin_vel_fine` (weight 1.0) and `tracking_ang_vel_fine` (weight 0.5), σ_f ∈ {0.02, 0.01}; (c) leave it.
- Selection rule, fixed now, before the check: hold A3's gait fixed (A3's policy commanded so that it walks at the
  target), at targets vx 0.1, 0.2, 0.3, 0.5, −0.3 and vy 0.25. Exact tracking must beat A3's own undershoot by ≥ 0.02 per
  step at every target, and beat the PD stand. Take the widest σ_f that passes; if none passes, no run C.
- Outcome of the check (`smoke/diag_step4_reward_landscape_*fine*`, gait-fixed margin of exact tracking over undershoot, per
  step, at vx 0.1 / 0.2 / 0.3 / 0.5 / −0.3 and vy 0.25): σ_f 0.02 gives +0.240 / +0.128 / +0.050 / **+0.011** / +0.108 /
  +0.255 and fails at 0.5 m/s. σ_f 0.01 gives +0.401 / +0.233 / +0.098 / +0.026 / +0.205 / +0.426 and beats the stand
  everywhere. **Choice: σ_f = 0.01.**
- DR for C: friction and kicks, not mass. The ablation (step 6) found mass cost tracking everywhere and bought nothing
  measurable; friction was free and kicks gave the push robustness.
- Budget: extend 4.5 → 5.3 GPU-h for one 200 M run (about 0.65 h with checks). Recorded before spending. Kill conditions
  K1 to K3 as registered.

## D13. EGL rendering pinned to GPU1 by a runtime check (machine 08:33Z)

- Found: `CUDA_VISIBLE_DEVICES` does not govern EGL. MuJoCo's EGL backend picks its own device. All renders so far (step 1
  to 5 videos) ran without a pin.
- Evidence: a test render held a graphics context on GPU 1 (bus 41:00.0, nvidia-smi type G, 182 MiB) and nothing on GPU0. So
  the default EGL device on this machine is GPU1, and the earlier renders most likely ran there. I cannot prove it after the
  fact: nvidia-smi keeps no history.
- Options: (a) set `MUJOCO_EGL_DEVICE_ID`, but finding the index that maps to GPU1 means trying index 0, which would open
  a context on GPU0; (b) keep the measured default and check it at run time.
- Choice: (b). `egl_guard.check()` runs in `render.render_qpos` after the first frame. It stops the program if this process
  is on any GPU other than 1. Smoke: it passes, and the process is on {1} during rendering.
- Reverse if: the driver or EGL enumeration changes. The guard then stops the render rather than using GPU0.
- Follow-up (15 Dec, before publication): every image and video in `media/` was re-rendered with the guard in place, and
  the guard was added to the one direct `mujoco.Renderer` call (`smoke/smoke_step1_cpu.py`). Every render was checked to run on
  GPU1.

## D12. Run B misses P2; recorded as a known miss, threshold unchanged (machine 08:29Z)

- Measured (`results.json`, CPU, repo scene): P1 0/10 falls, **P2 0.0442 m/s > 0.033**, P3 0/21 sweep falls, P4 traces
  ≤ 0.0025 mm. Export 1.3e-6.
- Where the error is: two commands. Lateral +0.25 m/s gives 0.156 m/s error (B walks at about 0.09 m/s there) and backward
  −0.3 m/s gives 0.090. B's deadband is wider than A3's: it does not move at vx = −0.2 m/s, where A3 does. Forward commands
  are better than A3's (0.3 m/s: 0.022 against 0.034; 0.8 m/s: 0.019 against 0.034).
- What DR bought: lateral push recovery up to 40 N s (one fall at +50 N s) against A3's 15 N s. Mechanical power is
  unchanged (64 W against 68 W).
- Options: (a) record the miss, keep the threshold; (b) tune B. (b) is out of the registered plan and budget.
- Choice: (a). `KNOWN_MISSES = {('B', 'P2')}` in `test_m16b.py`; README failure analysis. Only Arman can waive it.
- Reverse if: a fix to the deadband (D-note in step 7: a reward change) is pre-registered and run.

## D11. Budget extension from 3.0 to 4.5 GPU-h for the DR ablation, recorded before spending (machine 07:19Z)

- State: 1.08 GPU-h used before A3; A3 (07:05:37 on, about 0.83 GPU-h at its measured pace) brings it to about 1.9. The
  registered 3.0 GPU-h then covers one more 200 M run. The brief's 3 GPU-h were for the first policy (A3 is inside them);
  the user's instructions ask for a DR ablation, one change at a time, with curves.
- Interim evidence that A3 is worth building on (not a PREREG result; the final parameters count): eval speed error per step
  0.807, 0.193, 0.103 m/s at 0, 22.9, 45.9 M; the 45.9 M checkpoint on CPU MuJoCo through module 16's harness: 0/10 falls,
  mean speed error 0.036 m/s.
- Plan and cost:
  - B (A3 + friction + mass + pushes, as in PREREG), full 200 M: about 0.83 GPU-h. Inside the registered 3.0. Run first: it is
    the deployment candidate for P3 (friction sweep).
  - B1 (A3 + friction only), B2 (A3 + mass only), B3 (A3 + pushes only): each launched with the same 200 M schedule and
    `--num_evals 10`, so the reset period equals A3's (280 steps), and stopped after the eval at 114.7 M; compared with A3
    and B at the same steps. About 0.5 GPU-h each, 1.5 together. This is the extension.
  - Total 1.9 + 0.83 + 1.5 = 4.2, registered as 4.5 GPU-h to cover evaluation exports and the D1 to D3 re-run.
- Why shorter ablation runs: A3's speed error falls most in the first 50 M steps; 114.7 M shows where each DR term moves the
  curve, at 57 % of the cost. Their final numbers are not compared with full runs' final numbers.
- Terrain (the brief's optional extension) is out of this budget: it needs a heightfield or box terrain in the model, its own
  physics checks and a new run. Turning, backwards and lateral walking are in the command sampler already and are evaluated
  (step 5), not trained separately.
- Reverse if: B fails to walk (then the ablations are moot and the budget goes to diagnosing B), or A3 regresses before
  200 M (then A3's own failure analysis comes first).

## D10. Rule for A3, fixed before its first eval (machine 07:07Z)

- Budget used before A3: 1.08 of 3.0 GPU-h (ledger). A3 at the measured 90 to 150 k steps/s takes 0.4 to 0.65 GPU-h.
- A3 runs to the end if its speed error per eval step is at or below 0.5 m/s at the 91.75 M eval (45.9 %). Otherwise it stops
  there, the first-policy phase is reported as not reached within these three runs, and any next attempt (candidate: U's
  Go2 reward set, which has no energy or clearance terms and a 10x larger air-time reward) is a new decision with its own
  pre-check (`smoke/diag_step4_reward_landscape.py`) and a budget statement first.
- If A3 passes, it is the policy evaluated against PREREG P1 to P4, labelled as A3 with its two scale changes, and the DR runs
  B1 to B3 and B use A3's reward scales.
- Outcome (07:30Z): A3 at 91.75 M: speed error 0.087 m/s per step (0.807, 0.193, 0.103, 0.096, 0.087 at 0 to 91.75 M);
  A3 continues to 200 M.

## D9. Under the registered reward, standing out-scores a known walking gait; plan if A2 also stalls (machine 06:55Z)

- Measurement (`smoke/diag_step4_reward_landscape.py`, `.json`; CPU MuJoCo, the env's own reward functions and bookkeeping,
  command (0.5, 0, 0), mean scaled reward per 20 ms step over 2 to 6 s):
  - W, module 09's trot (0.498 m/s): 1.162 (tracking_lin_vel +0.983, energy -0.314, feet_clearance -0.328, pose +0.436);
  - S, run A's last checkpoint (0.001 m/s): 1.237;
  - H, PD hold of the home pose (no policy): 1.309.
  So the reward PPO maximises ranks standing above a gait that tracks the command. The energy cost (P's scale 0.001 on
  sum |dq| |tau|; module 09 spends 314 W of it) and the foot-clearance cost (P's -2.0 on sum |z_foot - 0.1 m| sqrt(|v_foot|))
  each cancel more than half of what walking gains in tracking. This explains run A without the horizon of D8.
- Why P's Go1 still walks with these scales is not measured here; Go1 is lighter (about 12 kg against 15.2 kg) and P's Go1
  model has feet-only contacts. I did not check P's published curves for its walking onset.
- Rule, fixed before A2's result: A2 (D8) runs under the same check. If A2's eval speed error per step is above 0.5 m/s at
  its eval nearest 50 % of steps, A2 stops and A3 runs with energy x 0.2 (to -0.0002) and feet_clearance x 0.25 (to -0.5),
  nothing else changed, `--num_evals 10`. The two scales are chosen so that W out-scores H by at least 20 % in the same
  diagnosis (expected from the measured terms: W 1.66, H 1.33); this is re-measured with the edited scales before launch,
  and if it does not hold, A3 does not launch.
- Why these two terms and not U's whole Go2 reward set: they are the two measured causes; changing only them keeps every
  other term comparable with A and A2. U (unitree_rl_gym go2_config) has neither term, so dropping their weight moves toward a
  published Go2 recipe.
- Reverse if: A2 walks (speed error <= 0.5 at 50 %): then the horizon was enough and the registered reward stands.
- Outcome (07:05Z): pre-check with the edited scales: W 1.659, S 1.250, H 1.326 per step (W/H = 1.25 >= 1.20; file
  `smoke/diag_step4_reward_landscape_energy-0.0002_feet_clearance-0.5.json`). A2 at 91.75 M (45.9 %): speed error 0.744 m/s;
  A2 stopped 07:05:37, A3 launched 07:05:37.

## D8. Run A's reset period is half of Playground's; stopping rule fixed before more results (machine 06:38Z)

- Finding (self-reported configuration error): brax resets all environments after every training epoch, and the epoch length
  depends on `num_evals`: `ceil(num_timesteps / ((num_evals - 1) * 163 840 * num_resets_per_eval))` training steps. With my
  `--num_evals 21` an epoch is 7 training steps, so a training episode lasts at most 7 x 20 = 140 policy steps (2.8 s);
  Playground's Go1JoystickFlatTerrain uses `num_evals=10`: 14 steps, 280 policy steps (5.6 s). PREREG says "Playground's
  settings"; I treated `num_evals` as logging cadence and it is not. Every other PPO and reward setting matches P
  (compared line by line with `locomotion_params.py` and `go1/joystick.py` default_config at 06:37Z).
- Evidence so far (run A eval, per step): speed error 0.807, 0.809, 0.784 m/s at 0, 11.5, 22.9 M steps; yaw-rate error
  0.63, 0.22, 0.18 rad/s. It stands and turns, does not yet translate. No evidence yet that the horizon is the cause.
- Rule, fixed now: A continues as registered to its eval at 50 % of steps. If the eval speed error per step there is above
  0.5 m/s, A is stopped and A2 runs with `--num_evals 10` and nothing else changed. If it is at or below 0.5 m/s, A finishes.
  Either way A's curves and checkpoints are reported.
- Why 0.5 m/s: the eval command distribution has a mean commanded speed of about 0.8 m/s (measured: a standing policy scores
  0.807); 0.5 means the policy tracks a clear part of the commanded speed.
- Reverse if: none; this rule is the reversal.
- Outcome (06:47Z): eval at 103.2 M steps (51.6 %): speed error 0.810 m/s per step, above 0.5. A stopped at 06:47:12;
  A2 launched at 06:47:12 with `--num_evals 10`, everything else as A.

## D7. Run A's out-of-memory: cause found by test; cap Warp's CUDA-graph cache at 2 per callable (machine 06:29Z)

- D6's hypothesis (my concurrent smoke job) was WRONG: run A alone died again at exactly 6 881 280 steps (attempt 2,
  06:03:00 to 06:06:38). 6 881 280 = 6 brax epochs (7 training steps of 163 840 env steps each, then a full reset).
- Diagnosis by test (`runs/A_memdiag*/progress.jsonl`, new memory accounting in `train.py`):
  - XLA's own use stays 1.5 to 2.2 GB; its pool steps from 2 210 to 4 258 MB at 5.9 M steps; nvidia-smi shows 7.1 of 12.2 GB
    at the moment Warp fails to allocate 9.4 MB (`prepare_convex_context`, a scratch array allocated inside the physics call).
  - Counting Warp's cached CUDA graphs per FFI callable (`A_memdiag2`): the busiest callable holds 2, 3, 4, 5, 6 graphs at
    0, 2.46, 3.60, 4.75, 5.90 M steps [corrected 15 Dec from "2.6, 3.6, 4.9, 5.9", which misread `runs/A_memdiag2/progress.jsonl`], one more per epoch, and the run dies capturing the 7th. In `GraphMode.WARP` (MJX's
    default) Warp captures a new graph whenever XLA passes new buffer addresses (after every brax reset here), keeps up to 32,
    and each graph keeps its in-graph allocations for 8192 envs.
- Options tested, same config, each to past the old crash point and the first eval at 11.47 M steps:
  - (a) `graph_mode=WARP_STAGED` (fixed staging buffers): survives; eval reward 18.09; 44 895 env steps/s.
  - (b) `GraphMode.WARP` with Warp's own `graph_cache_max` setter at 2 (`train.py --graph_cache_max 2`): survives; graphs per
    callable never above 2; eval reward 18.19; 70 720 env steps/s.
  - (c) 4096 envs: not tested; it would only postpone the growth.
- Choice: (b). The same kernels and the same physics as every check so far (graph replay versus fresh capture launches the
  same kernels; only the cache size changes), 58 % faster than (a), which matters with a 3 GPU-h budget.
- Not a change to the MDP or to PPO (the PREREG items). `train.py` and `go2_env.py` hashes differ from PREREG.sha256 by: the
  memory accounting, the cap option, the `graph_mode` option (default unchanged), and the DR code (off for A; D6 test).
- Diagnosis cost 0.30 GPU-h (ledger), charged to the budget.
- Reverse if: a run with the cap is slower than 50 000 steps/s or dies again; then (a).

## D6. Run A attempt 1 crashed (Warp out of memory); no other GPU1 job of mine while training (machine 06:02Z)

- What happened (self-reported error): run A started 05:55:27 and died at 6.88 M steps (last record 05:58:14) with
  `Warp CUDA error 2: out of memory` while I ran the DR smoke (`smoke/smoke_step4_dr.py`, 05:57 to 05:59) in a second process
  on GPU1. The smoke built and compiled about ten single-env and 64-env programs. Before it, run A held 4.2 GB of 12.2 GB.
  GPU1 also carries a process from other work on this machine (854 MiB); I left it alone.
- Test of the cause: relaunch A alone (06:03:00) with GPU1 memory logged every 5 s (`runs_A_gpumem.log`). If A alone
  completes, the cause is my concurrent process; if it dies again, the cause is A's own growth and the env count changes
  (new decision first).
- Rule from now on: while a training run is on GPU1, my other GPU work waits; CPU-only work (tests on JAX CPU, evaluation in
  `.venv-modules`, figures, writing) continues.
- The crashed attempt is kept as `runs/A_crash1` and `runs_A_crash1.log`. Its 2.8 min (05:55:27 to 05:58:14) are charged to
  the PREREG budget.
- D0 (DR off = registered MDP) as first written, bitwise-equal GPU rollouts, FAILED (1.8e-4). Cause found by test: the
  registered env run twice differs by 4.4e-4 m, so bitwise GPU equality is not a property this stack has (Warp atomics).
  Replaced by a test that can pass or fail on the real question: the lowered StableHLO of reset and step must be identical
  (`smoke/smoke_step4_dr_d0hlo.py`, positive control: the same env lowered twice is identical; negative control: dr_mass on
  differs). It FAILED once more and found a real difference: my DR edit had added three unused fields to the state, which
  changes the compiled program's arguments. Fixed (fields exist only when that DR is on); then PASS. D1 to D3 (friction and
  mass against CPU MuJoCo to 0.003 mm and 0.0006 mm, kick timing and size) passed before the fix and are re-run before B1.
- Reverse if: A dies again alone.

## D5. Pre-registration written and frozen; run A launched (machine 05:55:15Z, real about 06:43:36Z)

- `PREREG.md` sha256 4a14ef37fd9399a32d889b8fe935a71430c02a2262901b791eebe2b2338c9c8e; code hashes of go2_env.py,
  go2_model.py, train.py, evaluate.py, policy_np.py at registration in `PREREG.sha256`.
- Success = P1 (0/10 falls), P2 (mean speed error <= 0.033 m/s), P3 (0/21 falls in the friction sweep), P4 (CPU evaluation of
  an MJX-trained policy, plus a 0.5 s trace agreement); budget 3.0 GPU-h for runs A, B1, B2, B3, B; kill conditions K1-K3.
- Evaluated parameters are each run's final.pkl, not a best checkpoint, so that checkpoint selection cannot bias the result.
- Domain randomisation for runs B1-B3 is specified in PREREG but not yet written in go2_env.py; it is added with defaults
  off, so run A's MDP is unchanged (to be checked by re-running E1 and the reward unit tests after the edit).
- Reverse if: none; changes after this point are new decisions.

## D4. Contact flag for the foot rewards: MuJoCo contact existence, not load (machine 05:30Z)

- Options: (a) foot sphere centre below radius + 5 mm (my first guess, 27 mm); (b) below radius + geom margin (23 mm),
  which is exactly when MuJoCo creates a contact; (c) contact normal force above 1 N, read from the constraint solver.
- Evidence (`smoke/smoke_step2_contact.py`, module 09 trot 0.5 m/s, 4004 foot-ticks): agreement with "force > 1 N" is 0.906
  for (a) and 0.924 for (b); no threshold from 20 to 30 mm reaches the 95 % I wrote before the run (best 0.932 at 20 mm),
  so the check is a FAIL as written. Diagnosis by test (`scratchpad diag`): (b) equals MuJoCo's contact list exactly (all
  contacts have z <= 22.96 mm, all non-contacts z >= 23.38 mm); 11.5 % of the contacts MuJoCo lists carry 0 N (soft
  contact present but unloaded at lift-off and touchdown). The disagreement is physical, not a threshold error.
- Choice: (b). It is what Playground's `feet_floor_found` sensor reports (P uses contact existence), it is cheap in MJX,
  and it is exact against MuJoCo's own contact list. (c) would need the Warp constraint forces per foot in the batch.
- Reverse if: the feet_air_time or feet_slip terms train a visibly wrong gait (e.g. feet hovering just above the floor to
  game the air-time term). Then switch to (c).

## D3. Training physics: MJX with the Warp backend on the repository's own model, unmodified (machine 05:33Z)

- Options: (1) MJX impl=jax on a cheap 'train' model (feet-only contacts, 4 ms, 4 solver iterations; Playground style);
  (2) MJX impl=warp on the same 'train' model; (3) MJX impl=warp on the repo's scene.xml unchanged (2 ms, elliptic cone,
  impratio 100, condim 6, 100 iterations, all collision geoms); (4) CPU MuJoCo processes + PyTorch PPO.
- Evidence (step 0, `smoke/step0_throughput*.json`, GPU1, fresh processes): policy steps/s at 8192 envs: (1) 154 706,
  (2) 196 847, (3) 188 304; (3) at 4096: 147 652. CPU (4), 16 processes at load average 28 to 32: 16 819 on the repo model,
  46 175 on 'train'. MJX impl=jax cannot load the repo model at all (`NotImplementedError: cylinder-box collisions`).
  Step 1: Warp on the repo model follows CPU MuJoCo on the same 1 s rollout to 0.00055 mm and 6.5e-6 rad (C3); the 'train'
  model differs from the repo model by 23.1 mm and 0.135 rad on that rollout (`gap_train_vs_repo_cpu`).
- Choice: (3). It is 11 times the CPU rate on the repo model, within 5 % of the cheap model's rate, and it removes the
  model gap: the policy trains on the physics it is evaluated on. The sim-to-sim check then measures float32 GPU against
  float64 CPU and the harness's 4 ms torque hold, not a different contact model.
- Cost: Warp needs `naconmax`/`njmax` sized per env; at 4096 and 8192 envs in one process after JAX preallocation it ran
  out of memory (run 1), and needs `XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- Reverse if: PPO training at the needed batch does not fit in 12 GB with this model, or step time with PPO updates drops
  below about 50 000 policy steps/s; then (2) with iterations raised (C1b: at 50 iterations Warp and CPU agree to 8.8e-5 mm).

## D2. S1b (PD hold within 1 cm) failed; training goes ahead with the Playground gains (machine 05:15Z)

- Evidence: `smoke/step1_cpu.json`. With joint PD to the home keyframe and no feed-forward the base sinks 35.6 mm (Kp 35,
  Kd 0.5; Playground Go1) and 75.5 mm (Kp 20, Kd 0.5; unitree_rl_gym Go2). Cause found by test (`smoke/diag_step1_sag.json`):
  the PD must deflect before it makes the static torque. Kp x knee error is 7.12, 6.43, 6.15, 6.02 N m for Kp 35 to 280,
  against the statics value |J^T f| = 6.18 N m (T2b); base sag from statics minus the 6.25 mm the soft contact rises while
  settling predicts the measured sink within 3 mm at every Kp (T1b); with feed-forward J^T f the hold stays within 7.5 mm
  (T3). The model is not at fault. My first versions of T1 (sign error) and T2 (a negative ratio passed) were wrong; both
  bugs are kept in the report.
- Choice: keep Kp 35, Kd 0.5 and action scale 0.5 (Playground Go1 joystick). The policy outputs position offsets and learns
  the offset that holds the body; that is how position-target policies work (R, P). S1b stays FAIL as written (it named
  the training gains); it is listed for Arman.
- Reverse if: the trained policy cannot hold height (standing base height error > 1 cm in the step 5 evaluation).

## D1. Two venvs; the evaluation runs in the module venv (machine 05:12Z)

- Options: (a) install JAX/torch into `.venv-modules`; (b) a separate venv.
- Evidence: `modules/MODULE_SPEC.md` says "Install nothing new" for the module venv (no torch); the brief (`RL_BRIEF.md`)
  allows package installs for this task. `modules/setup.sh` rebuilt `.venv-modules` here with MuJoCo 4.1.0, and module 16's
  `validate.py --quick` reproduced every one of its 22 re-measured keys on it (module 09 mean speed error 0.016446 m/s,
  DAgger 0.016647 m/s; copy in `smoke/m16_quick_rerun_2026-12-15.json`; the only change is the timing ratio, 147 against 196).
- Choice: (b). `.venv-rl` (jax 0.12.1 CUDA 12, mujoco/mujoco-mjx 4.1.0, mujoco-warp + warp-lang 1.20.1, brax 0.14.2) trains;
  evaluation of the saved policy runs in `.venv-modules` with a numpy forward pass, through module 16's own `rollout`.
  `.venv-torch` (torch 2.11 cu128) was created for the CPU fallback; it is not used (D3).
- Side finding: PyPI `playground` after 0.2.0 is no longer the JAX/MJX package (README of google-deepmind/mujoco_playground,
  commit f941964: the JAX envs moved to `rss2025/`). I stopped that install and read the rss2025 code instead.
- Reverse if: the two venvs' MuJoCo versions differ (both 4.1.0 here).
