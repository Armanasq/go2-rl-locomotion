#!/bin/bash
# PREREG addendum 6, per run: addendum 3's deadband criterion (extend.py, CPU MuJoCo) on the final policy of each seed run.
# Four at a time; each writes runs/<run>/extend.json and runs/<run>/extend.log. No deletes.
set -u; cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
run() { .venv-eval/bin/python extend.py runs/$1/final.npz > runs/$1/extend.log 2>&1 && log "$1 done" || log "$1 FAIL"; }
log start
printf '%s\n' C_s1 C_s2 N_s0 N_s1 N_s2 NH_s0 NH_s1 NH_s2 | xargs -P 4 -I{} bash -c "$(declare -f run log); run {}"
log EXIT
