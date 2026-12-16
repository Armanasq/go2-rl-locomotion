# GPU1 ledger

Wall time of every process of mine that held GPU1 (CUDA_VISIBLE_DEVICES=1). Machine clock (`date -u`, 48 min 21 s behind
real UTC). GPU0 was never used by this work.

## Before the PREREG (smoke work, not counted against the PREREG budget)

| What | Machine start → end | Minutes | Source |
|---|---|---|---|
| step 0 quick benchmark (GPU part of a 6.7 min run that also did CPU) | 05:16:25 → 05:23:09 | ≤ 6.7 | shell timestamps |
| step 0 full benchmark | 05:23:26 → about 05:28 | ≤ 5 | `smoke/step0_throughput.log`, tmux |
| step 0 fresh-process reruns (Warp repo 2048-8192, 4 configs) | about 05:28 → 05:32 | ≤ 4 | shell |
| step 1c MJX vs CPU, two runs | about 05:32 → 05:35 | ≤ 3 | shell |
| step 2 env smokes, blow-up diagnosis, termination test | about 05:36 → 05:46 | ≤ 8 | shell |
| pipeline smoke training (3 attempts, 2.4 min the one that finished) | 05:46:50 → 05:50:40 | ≤ 4 | `runs_smoke_train.log` |
| export checks and sim-to-sim trace (smoke policy) | about 05:51 → 05:54 | ≤ 3 | shell |
| total, upper bound | | ≤ 34 min (0.57 GPU-h) | |

## PREREG budget: 3.0 GPU-h for runs A, B1, B2, B3, B (registered machine 2026-12-15 05:55:15Z)

| Run | Machine start → end | GPU-h | Cumulative | Note |
|---|---|---|---|---|
| A attempt 1 | 05:55:27 → 05:58:20 | 0.048 | 0.048 | died: Warp OOM at 6.88 M steps (D6, D7) |
| A attempt 2 | 06:03:00 → 06:06:38 | 0.061 | 0.109 | died: Warp OOM at 6.88 M steps again, run alone (D7) |
| DR smoke + D0 diagnosis + HLO check (between attempts) | about 05:57 → 06:02 | 0.06 | 0.17 | GPU1, my smoke jobs |
| A_memdiag (reproduction with XLA memory accounting) | 06:09:27 → 06:12:50 | 0.056 | 0.23 | died at 6.88 M again (D7) |
| A_memdiag2 (Warp graph counting) | 06:13:23 → 06:16:50 | 0.058 | 0.28 | died at 6.88 M; 1 graph per epoch (D7) |
| A_staged_diag (WARP_STAGED test) | 06:16:59 → 06:23:40 | 0.112 | 0.40 | stopped at 12.8 M, passed |
| A_cap2_diag (graph cache cap 2 test) | 06:24:08 → 06:28:50 | 0.078 | 0.47 | stopped at 12.6 M, passed |
| A (graph cache cap 2) | 06:29:06 → 06:47:12 | 0.302 | 0.77 | stopped at 103 M by the D8 rule (speed error 0.81 m/s) |
| A2 (num_evals 10, D8) | 06:47:12 → 07:05:37 | 0.307 | 1.08 | stopped at 91.8 M by the D9 rule: at 91.8 M speed error 0.744 m/s |
| A3 (energy x0.2, feet_clearance x0.25, D9) | 07:05:37 → 07:43:52 | 0.638 | 1.71 | finished 200 M |
| A3 export check, 3 sim-to-sim traces, DR smoke D0-D4, D0 HLO | 07:43:58 → 07:47:50 | 0.064 | 1.78 | |
| B (A3 + friction, mass, pushes DR, D11) | 07:48:01 → 08:25:00 | 0.616 | 2.40 | finished 200 M |
| B export check, 3 sim-to-sim traces | 08:25:10 → 08:26:54 | 0.029 | 2.43 | |
| B1, B2, B3 (one DR each, run_ablation.sh) | 08:27:02 → 09:32:59 | 1.099 | 3.53 | each stopped after its 114.7 M eval; 0.37 h each, not the 0.25 h I estimated in D11 (startup and eval overhead); inside the 4.5 h extension |

CPU-only work (evaluation, analysis, rendering on GPU1 EGL contexts of about 0.2 GB, D13) is not counted as GPU-hours. [Superseded 15 Dec (D18): PREREG counts rendering, so rendering is now counted; the untimed sessions before 15:05 are an estimated row below.]
| D14: budget extended 4.5 → 5.3 GPU-h for run C, recorded in DECISIONS before spending | | | | |
| D0 HLO re-test, C training smoke (3.3 M steps, 2048 envs) | 11:37 → 11:44:05 | 0.09 | 3.62 | |
| C (A3 + fine tracking kernel, friction + kick DR, D14) | 11:44:25 → 12:24:34 | 0.669 | 4.29 | finished 200 M |
| C export check, 3 sim-to-sim traces | 12:24:43 → 12:26:13 | 0.025 | 4.32 | |
| HLO re-test, D training smoke | 12:29 → 12:35:26 | 0.10 | 4.42 | |
| D (C + turn-in-place sampling 0.15, D15) | 12:35:31 → 13:13:34 | 0.634 | 5.05 | finished 200 M |
| D export check, 3 sim-to-sim traces | 13:22 → 13:24 | 0.03 | 5.08 | inside D14's 5.3 GPU-h; no budget left for another run |
| Cd training smoke (D16; budget 6.5) | 13:43:12 → 13:46:52 | 0.06 | 5.14 | ckpt steps = hand values |
| Cd (C rerun, checkpoint every epoch, D16) | 13:47:00 → 14:30:15 | 0.721 | 5.86 | 91 ckpts at k × 2 293 760, hand values matched |
| Cd export check + 3 sim-to-sim traces | 14:32:24 → 14:35:29 | 0.03 | 5.89 | run alongside the N smoke |
| D17 HLO re-test, N and NH training smokes, exports, traces | 14:50:15 → 15:02:42 | 0.207 | 6.10 | smokes |
| G1 training smoke, attempt 1 (D20): crashed at the first progress callback, KeyError in train_g1.py (my bug) | 14:51:53 → 15:08:16 | 0.273 | 6.37 | shared GPU1 with N_s0 |
| Rendering before 15:05, untimed (D18): six sessions from file timestamps (11:49–11:56, 12:35–12:38, 13:26–13:29, 13:57–14:05, 14:19–14:24, 15:01–15:03), upper bound, counted in full although EGL used about 0.2 GB and little compute | 11:49 → 15:03 (six sessions) | 0.42 | 6.79 | estimate; PREREG counts rendering, line 38 of this file said otherwise and is superseded |
| Cd videos, clips and posters (EGL rendering on GPU1) | 15:26:30 → 15:32:23 | 0.098 | 6.89 | rendering, timed |
| N_s0 (D17: N, seed 0) + export check + 3 traces | 15:02:42 → 15:38:36 | 0.598 | 7.49 | finished 200 M |
| Hero still re-render (EGL, GPU1) | 15:42:51 → 15:42:53 | 0.01 | 7.50 | rendering, timed |
| Hero still re-render 2 (EGL, GPU1) | 15:43:07 → 15:43:09 | 0.01 | 7.51 | rendering, timed |
| Hero still re-render 3 (EGL, GPU1) | 15:43:52 → 15:43:55 | 0.01 | 7.52 | rendering, timed |
| G1 training smoke, attempt 2 (D20) | 15:15:33 → 15:55:13 | 0.661 | 8.18 | shared GPU1 with the D17 queue |
| C_s1 (D17: C, seed 1) + export check + 3 traces | 15:38:36 → 16:15:16 | 0.611 | 8.79 | finished 200 M |
| G1 evaluation smoke (addendum 7): E1 FAIL, E2 and E3 PASS (D23) | 15:55:42 → 16:20:01 | 0.405 | 9.19 | shared GPU1 with the D17 queue |
| G1 E1 diagnosis (diag_reset_obs.py, diag_reset_qacc.py), CPU only | 16:02 → 16:21 | 0 | 9.19 | no GPU |
| NH_s0 (D17: NH, seed 0) + export check + 3 traces | 16:15:16 → 16:53:17 | 0.634 | 9.82 | finished 200 M |
| C_s2 (D17: C, seed 2) + export check + 3 traces | 16:53:17 → 17:34:03 | 0.679 | | finished 200 M |
| Progression video smoke (EGL rendering, GPU1), two attempts | 18:01:20 → 18:02:22 | 0.02 | | rendering, timed |
| Progression video smoke 3 (EGL rendering, GPU1) | 18:02:54 → 18:03:16 | 0.01 | | rendering, timed |
| Progression video, full (EGL rendering, GPU1; 91 CPU rollouts, 20 rendered) | 18:03:37 → 18:05:28 | 0.031 | | rendering, timed |
| N_s1 (D17: N, seed 1) + export check + 3 traces | 17:34:03 → 18:07:11 | 0.552 | | finished 200 M |
| NH_s1 (D17: NH, seed 1) + export check + 3 traces | 18:07:11 → 18:47:01 | 0.664 | | finished 200 M |
| N_s2 (D17: N, seed 2) + export check + 3 traces | 18:47:01 → 19:25:00 | 0.633 | | finished 200 M |
| NH_s2 (D17: NH, seed 2) + export check + 3 traces | 19:25:00 → 20:03:04 | 0.634 | | finished 200 M |
| Note (D24): from about 19:36Z GPU1 also ran another project's job (attitude-inductive-bias, 2.9 GB); NH_s2's last 27 min and G1 ran on a shared GPU1 | | | | |
| G1 (D24, shared GPU1), stopped by D25 at 10.6 M steps | 20:03:05 → 20:23:59 | 0.348 | | stopped; rerun queued |
| G1 (D21: Playground G1 joystick, seed 0, 200 M) | 05:41:48 → 07:19:58 | 1.636 | | finished 200 M |
| G1 evaluation, MJX and CPU (D21) | 07:19:58 → 07:58:58 | 0.65 | | humanoid/runs/G1/final.pkl |
| G1nv smoke (D26: training 5 M, S1, S2; shared GPU1) | 14:38:09 → 15:17:05 | 0.649 | | smoke |
| G1nv (D26: Playground G1 joystick, seed 0, 200 M) | 16:47:06 → 18:41:02 | 1.899 | | finished 200 M |
| G1nv evaluation, MJX and CPU (D26) | 18:41:02 → 19:42:02 | 1.017 | | humanoid/runs/G1nv/final.pkl |
