#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Fine-tune the hooded catcher (best base policy) on the webcam env with heavy randomization.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-v2t_cam_mix}   # RUN=<new name> bash launch/train/v2t_cam_mix.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher v2t --env cam --restore runs/rl/v2t_cam/params_000032768000.pkl --difficulty mixed \
  --envs 4096 --steps 200_000_000 --evals 34 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
