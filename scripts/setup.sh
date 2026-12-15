#!/bin/bash
# One-time setup from a fresh clone:  scripts/setup.sh
#   1. check out go2-nav-sim (the simulation, Go2 model loader, module 09 controller and module 16 evaluation harness this
#      project builds on) at the pinned commit into third_party/go2-nav-sim. Nothing of it is copied into this repository.
#   2. fetch the pinned MuJoCo Menagerie Go2 model with go2-nav-sim's own script.
# Python environments: see README, "Install" (requirements-eval.txt, requirements-rl.txt).
set -eo pipefail
cd "$(dirname "$0")/.."
UP=https://github.com/Armanasq/go2-nav-sim.git
SHA=$(python3 -c "import re,pathlib; print(re.search(r\"NAV_SIM_COMMIT = '([0-9a-f]+)'\", pathlib.Path('paths.py').read_text()).group(1))")
DST=third_party/go2-nav-sim
if [ ! -d "$DST/.git" ]; then
  mkdir -p third_party && git init -q "$DST" && git -C "$DST" remote add origin "$UP"
  git -C "$DST" fetch -q --depth 1 origin "$SHA" && git -C "$DST" checkout -q FETCH_HEAD
fi
[ "$(git -C "$DST" rev-parse HEAD)" = "$SHA" ] || { echo "third_party/go2-nav-sim is not at $SHA"; exit 1; }
[ -f "$DST/modules/assets/unitree_go2/scene.xml" ] || bash "$DST/modules/fetch_go2.sh"
echo "go2-nav-sim $(git -C "$DST" rev-parse --short HEAD) and the Go2 model are in $DST"
