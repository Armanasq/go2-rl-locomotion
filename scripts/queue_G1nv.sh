#!/usr/bin/env bash
# (D26) G1nv: as D21's G1 (Playground's G1JoystickFlatTerrain, 200 M steps, seed 0) without pelvis linear velocity, on GPU1, capped at 6.0 h, then
# addendum 7's evaluation, if the G1nv smoke passed (humanoid/smoke_g1nv.json). tmux run-go2-g1nv, log runs_G1nv.log.
set -u; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
ledger() { echo "| $1 | $2 → $(date -u +%H:%M:%S) | $(python3 -c "import datetime as d; a=d.datetime.strptime('$2','%H:%M:%S'); b=d.datetime.strptime('$(date -u +%H:%M:%S)','%H:%M:%S'); print(round(((b-a).seconds)/3600, 3))") | | $3 |" >> GPU_LEDGER.md; }
# D25: start G1nv once GPU1 runs no other compute process (checked every 60 s; free for 10 checks in a row).
# D28: SKIP_WAIT=1 starts at once (Arman, GPU1 near idle).
free=0; [ "${SKIP_WAIT:-0}" = 1 ] && free=10; while [ $free -lt 10 ]; do
  n=$(nvidia-smi --id=1 --query-compute-apps=pid --format=csv,noheader | grep -c .)
  [ "$n" = 0 ] && free=$((free+1)) || free=0; sleep 60; done
log "GPU1 free for 10 min"
python3 -c "import json,sys; sys.exit(0 if json.load(open('humanoid/smoke_g1nv.json'))['pass_'] else 1)" \
  || { log "G1nv smoke not PASS: G1nv not started"; exit 1; }
log "G1nv starts"
T=$(date -u +%H:%M:%S)
timeout 6h .venv-hum/bin/python humanoid/train_g1.py --name G1nv --no_linvel --seed 0 > humanoid/runs_G1nv_train.log 2>&1; st=$?
if [ "$st" = 124 ]; then log "G1nv stopped at the 6.0 h cap (D26)"; ledger "G1nv (D26), stopped at the 6.0 h cap" "$T" "cap"
elif [ "$st" != 0 ]; then log "G1nv train FAIL exit $st"; ledger "G1nv (D26) FAILED" "$T" "exit $st"; exit 1
else log "G1nv trained"; ledger "G1nv (D26: Playground G1 joystick, seed 0, 200 M)" "$T" "finished 200 M"; fi
P=humanoid/runs/G1nv/final.pkl; [ -f "$P" ] || P=$(ls humanoid/runs/G1nv/ckpt_*.pkl | tail -1)
T=$(date -u +%H:%M:%S)
.venv-hum/bin/python humanoid/evaluate_g1.py "$P" > humanoid/runs_G1nv_eval.log 2>&1 && log "G1nv evaluated ($P)" || log "G1nv evaluate FAIL"
ledger "G1nv evaluation, MJX and CPU (D26)" "$T" "$P"
log EXIT
