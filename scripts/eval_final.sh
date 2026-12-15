#!/usr/bin/env bash
# CPU evaluation of a finished run's final policy: validate.py (P1-P4) and the battery on final.npz. Usage: eval_final.sh <run>
set -u; cd "$(dirname "$0")/.."; r=$1
.venv-eval/bin/python validate.py $r > runs/$r/validate.log 2>&1 || { echo "validate FAIL $r"; exit 1; }
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-eval/bin/python dynamics/battery.py runs/$r/final.npz runs/$r/battery/final > runs/$r/battery.log 2>&1 || { echo "battery FAIL $r"; exit 1; }
echo "eval done $r"
