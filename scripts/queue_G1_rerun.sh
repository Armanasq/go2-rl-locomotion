#!/usr/bin/env bash
# (D25 rerun) D21: G1 (Playground's G1JoystickFlatTerrain, 200 M steps, seed 0) on GPU1 after the D17 queue, capped at 6.0 h, then
# addendum 7's evaluation if the evaluation smoke passed. tmux run-go2-g1, log runs_G1.log.
set -u; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
ledger() { echo "| $1 | $2 → $(date -u +%H:%M:%S) | $(python3 -c "import datetime as d; a=d.datetime.strptime('$2','%H:%M:%S'); b=d.datetime.strptime('$(date -u +%H:%M:%S)','%H:%M:%S'); print(round(((b-a).seconds)/3600, 3))") | | $3 |" >> GPU_LEDGER.md; }
# D25: rerun of G1 once GPU1 runs no other compute process (checked every 60 s; free for 10 checks in a row).
free=0; while [ $free -lt 10 ]; do
  n=$(nvidia-smi --id=1 --query-compute-apps=pid --format=csv,noheader | grep -c .)
  [ "$n" = 0 ] && free=$((free+1)) || free=0; sleep 60; done
log "GPU1 free for 10 min"
python3 -c "import json,sys; sys.exit(0 if json.load(open('humanoid/smoke_evaluate_g1.json'))['pass_with_D23_waiver'] else 1)" \
  || { log "evaluation smoke not PASS (with the D23 waiver): G1 not started"; exit 1; }
log "G1 starts"
T=$(date -u +%H:%M:%S)
timeout 6h .venv-hum/bin/python humanoid/train_g1.py --name G1 --seed 0 > humanoid/runs_G1_train.log 2>&1; st=$?
if [ "$st" = 124 ]; then log "G1 stopped at the 6.0 h cap (D21)"; ledger "G1 (D21), stopped at the 6.0 h cap" "$T" "cap"
elif [ "$st" != 0 ]; then log "G1 train FAIL exit $st"; ledger "G1 (D21) FAILED" "$T" "exit $st"; exit 1
else log "G1 trained"; ledger "G1 (D21: Playground G1 joystick, seed 0, 200 M)" "$T" "finished 200 M"; fi
P=humanoid/runs/G1/final.pkl; [ -f "$P" ] || P=$(ls humanoid/runs/G1/ckpt_*.pkl | tail -1)
T=$(date -u +%H:%M:%S)
.venv-hum/bin/python humanoid/evaluate_g1.py "$P" > humanoid/runs_G1_eval.log 2>&1 && log "G1 evaluated ($P)" || log "G1 evaluate FAIL"
ledger "G1 evaluation, MJX and CPU (D21)" "$T" "$P"
log EXIT
