#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-v2t_gpu}   # RUN=<new name> bash launch/train/v2t_gpu.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
mkdir -p runs/rl/$RUN
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
python -u -m catch.train_mjx --catcher v2t --envs 4096 --steps 100_000_000 --evals 20 --eval_envs 2048 --name $RUN 2>&1 | grep --line-buffered -v -iE "warn|bfc_allocator|cuda_timer" > runs/rl/$RUN/train.log
echo "EXIT $?" >> runs/rl/$RUN/train.log
