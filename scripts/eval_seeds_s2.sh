#!/bin/bash
# CPU evaluation of N_s2 and NH_s2 as each finishes in the D17 queue (runs in parallel with GPU training). No deletes.
set -u; cd "$(dirname "$0")/.."
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
for r in N_s2 NH_s2; do
  until grep -qE "^\[.*\] $r done|$r train FAIL" runs_queue_D17.log; do
    tmux has-session -t run-go2-queue 2>/dev/null || { grep -q "$r done" runs_queue_D17.log || { log "queue ended without $r done"; exit 1; }; }
    sleep 30; done
  grep -q "$r train FAIL" runs_queue_D17.log && { log "$r train FAIL: not evaluated"; exit 1; }
  log "eval $r"; bash scripts/eval_final.sh $r > runs_eval_$r.log 2>&1 || { log "eval FAIL $r"; exit 1; }
  log "$(tail -n 2 runs/$r/validate.log | head -1 | cut -c1-160)"
done
log "all evaluated"
