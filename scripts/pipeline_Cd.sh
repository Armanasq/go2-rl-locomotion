#!/usr/bin/env bash
# After the Cd battery: figures, videos, stills, explorer data. Figures and data on CPU; rendering via EGL on GPU1 (egl_guard).
set -u
cd "$(dirname "$0")/.."
log() { echo "[$(date -u +%H:%M:%SZ)] $*"; }
while tmux has-session -t run-go2-battery2 2>/dev/null; do sleep 30; done
grep -q "^EXIT 0" runs_battery_Cd.log || { log "Cd battery did not exit 0"; exit 1; }
log "figures"
(cd dynamics && ../.venv-eval/bin/python -W error figs.py Cd) || { log "figs FAIL"; exit 1; }
(cd dynamics && ../.venv-eval/bin/python -W error figs.py C methods) || { log "methods fig FAIL"; exit 1; }
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=1
T=$(date -u +%H:%M:%S)
for w in clips grid timelapse failures terrain; do
  log "video $w"; .venv-rl/bin/python dynamics/videos.py $w Cd || { log "video $w FAIL"; exit 1; }
done
.venv-rl/bin/python dynamics/stills.py posters Cd || { log "posters FAIL"; exit 1; }
echo "| Cd videos, clips and posters (EGL rendering on GPU1) | $T → $(date -u +%H:%M:%S) | | | rendering, timed |" >> GPU_LEDGER.md
log "explorer data"
(cd dynamics && ../.venv-eval/bin/python -W error site_data.py Cd) || { log "site_data FAIL"; exit 1; }
log "pipeline done"
