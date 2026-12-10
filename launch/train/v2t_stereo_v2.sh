#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Hooded catcher, stereo webcams, from scratch, with: measured arm response (sysid 2026-11-21), v2 observations
# (no release time; tracker lock/uncertainty; action history), difficulty skewed toward full realism.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-v2t_stereo_v2}   # RUN=<new name> bash launch/train/v2t_stereo_v2.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher v2t --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 \
  --envs 4096 --steps 300_000_000 --evals 46 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
