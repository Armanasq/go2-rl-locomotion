#!/usr/bin/env bash
# GPU queue for DECISIONS D17 / PREREG addendum 6. GPU1 only. Stops at the first failed check.
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=.venv-rl/bin/python
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
ledger() { echo "| $1 | $2 → $(date -u +%H:%M:%S) | $(python3 -c "import datetime as d; a=d.datetime.strptime('$2','%H:%M:%S'); b=d.datetime.strptime('$(date -u +%H:%M:%S)','%H:%M:%S'); print(round(((b-a).seconds)/3600, 3))") | | $3 |" >> GPU_LEDGER.md; }
check_export() { python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1], r['max_abs_diff'], r['pass_']); sys.exit(0 if r['pass_'] else 1)" "runs/$1/export_check.json"; }
check_trace() { python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1], r['A1_obs0_maxdiff'], r['pos_mm_0.5s'], r['A1_pass'], r['A2_pass']); sys.exit(0 if r['A1_pass'] and r['A2_pass'] else 1)" "$1"; }
traces() { for c in "0.5 0 0" "0 0.25 0" "0 0 0.8"; do $PY smoke/smoke_sim2sim_trace.py runs/$1/final.npz $c >/dev/null 2>&1 || return 1; done
           for f in runs/$1/sim2sim_trace_*.json; do check_trace "$f" || return 1; done; }

while tmux has-session -t run-go2-Cd 2>/dev/null; do sleep 30; done
grep -q "^EXIT 0" runs_Cd.log || { log "Cd did not exit 0"; exit 1; }
log "Cd finished"

T=$(date -u +%H:%M:%S); log "HLO test (default env unchanged)"
$PY smoke/smoke_step4_dr_d0hlo.py 2>&1 | grep '"D0_pass": true' || { log "HLO FAIL"; exit 1; }
for v in N NH; do
  log "smoke $v"
  grep -q "^done in" runs_${v}_smoke.log 2>/dev/null && [ -f runs/${v}_smoke/final.pkl ] && log "$v smoke training already done" || \
  $PY train.py --name ${v}_smoke --num_timesteps 3000000 --num_envs 2048 --num_evals 2 --graph_cache_max 2 \
      --env "$(cat smoke/${v}_env.json)" > runs_${v}_smoke.log 2>&1 || { log "$v smoke train FAIL"; exit 1; }
  [ -f runs/${v}_smoke/final.pkl ] || { log "$v smoke train FAIL"; exit 1; }
  $PY export_check.py runs/${v}_smoke/final.pkl > runs/${v}_smoke/export_check.out 2>&1 && check_export ${v}_smoke || { log "$v export FAIL"; exit 1; }
  traces ${v}_smoke || { log "$v sim2sim FAIL"; exit 1; }
done
ledger "D17 HLO re-test, N and NH training smokes, exports, traces" "$T" "smokes"
log "smokes PASS"

for spec in "N_s0 N 0" "C_s1 C 1" "NH_s0 NH 0" "C_s2 C 2" "N_s1 N 1" "NH_s1 NH 1" "N_s2 N 2" "NH_s2 NH 2"; do
  set -- $spec; name=$1; cfg=$2; seed=$3
  if grep -q "^EXIT 0" runs_${name}.log 2>/dev/null; then log "$name already done"; continue; fi
  T=$(date -u +%H:%M:%S); log "train $name"
  $PY train.py --name $name --seed $seed --num_timesteps 200000000 --num_envs 8192 --num_evals 10 --graph_cache_max 2 \
      --env "$(cat smoke/${cfg}_env.json)" 2>&1 | tee runs_${name}.log | grep --line-buffered "\] step"
  st=${PIPESTATUS[0]}; echo "EXIT $st" >> runs_${name}.log
  [ "$st" = 0 ] || { log "$name train FAIL"; ledger "$name (D17) FAILED" "$T" "exit $st"; exit 1; }
  $PY export_check.py runs/$name/final.pkl > runs/$name/export_check.out 2>&1 && check_export $name || { log "$name export FAIL"; exit 1; }
  traces $name || { log "$name sim2sim FAIL"; exit 1; }
  ledger "$name (D17: $cfg, seed $seed) + export check + 3 traces" "$T" "finished 200 M"
  log "$name done"
done
log "queue finished"
