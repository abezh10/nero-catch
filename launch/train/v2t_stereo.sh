#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Hooded catcher, two webcams (stereo) + tracker, mixed difficulty, starting from the best base policy.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-v2t_stereo}   # RUN=<new name> bash launch/train/v2t_stereo.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher v2t --env cam --cams 2 --difficulty mixed \
  --restore runs/rl/v2t_gpu/params_000112066560.pkl \
  --envs 4096 --steps 200_000_000 --evals 34 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
