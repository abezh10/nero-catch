#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Hooded catcher, two webcams (stereo) + tracker, mixed difficulty, starting from the best base policy.
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/v2t_stereo
python -u -m catch.train_mjx --catcher v2t --env cam --cams 2 --difficulty mixed \
  --restore runs/rl/v2t_gpu/params_000112066560.pkl \
  --envs 4096 --steps 200_000_000 --evals 34 --eval_envs 2048 --name v2t_stereo > runs/rl/v2t_stereo/train.log 2>&1
echo "EXIT $?" >> runs/rl/v2t_stereo/train.log
