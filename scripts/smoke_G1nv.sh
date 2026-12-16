#!/bin/bash
# D26: G1nv training smoke (5 M steps) and the G1nv smoke checks S1, S2 on GPU1. Stops at the first failure. No deletes.
set -u; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
T=$(date -u +%H:%M:%S); log "G1nv training smoke"
.venv-hum/bin/python humanoid/train_g1.py --name G1nv_smoke --no_linvel --num_timesteps 5000000 --num_evals 2 > humanoid/runs_G1nv_smoke.log 2>&1 \
  || { log "G1nv training smoke FAIL"; exit 1; }
log "G1nv smoke checks"
.venv-hum/bin/python humanoid/smoke_g1nv.py humanoid/runs/G1nv_smoke/final.pkl > humanoid/runs_G1nv_smoke_check.log 2>&1 \
  || { log "G1nv smoke checks crashed"; exit 1; }
grep -q 'G1nv SMOKE PASS' humanoid/runs_G1nv_smoke_check.log && log "G1nv SMOKE PASS" || { log "G1nv SMOKE FAIL"; exit 1; }
echo "| G1nv smoke (D26: training 5 M, S1, S2; shared GPU1) | $T → $(date -u +%H:%M:%S) | $(python3 -c "import datetime as d; f='%H:%M:%S'; print(round((d.datetime.strptime('$(date -u +%H:%M:%S)',f)-d.datetime.strptime('$T',f)).seconds/3600,3))") | | smoke |" >> GPU_LEDGER.md
log EXIT
