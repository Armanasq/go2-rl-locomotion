#!/bin/bash
# DR ablation (DECISIONS D11): B1 friction, B2 mass, B3 pushes, each on A3's reward with the 200 M / num_evals 10 schedule
# (same reset period as A3 and B), stopped after the eval at 114 688 000 steps. Stops only the training process it started.
# Set CUDA_VISIBLE_DEVICES to the GPU to use (the runs here used one RTX 5070).
cd "$(dirname "$0")"
for R in B1 B2 B3; do
  ENVJ=$(cat smoke/${R}_env.json)
  echo "$(date -u +%T) start $R" | tee -a runs_ablation.log
  XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-rl/bin/python train.py --name $R --num_timesteps 200000000 --num_envs 8192 \
      --num_evals 10 --graph_cache_max 2 --env "$ENVJ" > runs_$R.log 2>&1 &
  PID=$!
  until [ -f runs/$R/ckpt_00114688000.pkl ] && grep -q '"step": 114688000, .*eval/episode_reward' runs/$R/progress.jsonl 2>/dev/null; do
    sleep 10; kill -0 $PID 2>/dev/null || break
  done
  sleep 5; kill $PID 2>/dev/null; wait $PID 2>/dev/null
  echo "$(date -u +%T) stop $R (exit after 114.7 M eval or own exit)" | tee -a runs_ablation.log
done
echo "$(date -u +%T) ABLATION DONE" | tee -a runs_ablation.log
