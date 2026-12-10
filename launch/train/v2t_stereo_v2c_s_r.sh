#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# (C) resumed after the 2026-11-23 17:02 crash. Original run v2t_stereo_v2c_s reached 10.5M steps; its last checkpoint
# is params_000006553600.pkl (eval 23.6%). Continue from it for the remaining 143.4M steps.
# STEP OFFSET: add 6,553,600 to this run's steps to line it up with v2t_stereo_v2c_s / the 150M comparison.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-v2t_stereo_v2c_s_r}   # RUN=<new name> bash launch/train/v2t_stereo_v2c_s_r.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher v2t --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --restore runs/rl/v2t_stereo_v2c_s/params_000006553600.pkl \
  --envs 4096 --steps 143_446_400 --evals 24 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
