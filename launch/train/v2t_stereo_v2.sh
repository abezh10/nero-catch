#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Hooded catcher, stereo webcams, from scratch, with: measured arm response (sysid 2026-11-21), v2 observations
# (no release time; tracker lock/uncertainty; action history), difficulty skewed toward full realism.
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/v2t_stereo_v2
python -u -m catch.train_mjx --catcher v2t --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 \
  --envs 4096 --steps 300_000_000 --evals 46 --eval_envs 2048 --name v2t_stereo_v2 > runs/rl/v2t_stereo_v2/train.log 2>&1
echo "EXIT $?" >> runs/rl/v2t_stereo_v2/train.log
