#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
cd $ROOT
mkdir -p runs/rl/v2t_gpu
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
python -u -m catch.train_mjx --catcher v2t --envs 4096 --steps 100_000_000 --evals 20 --eval_envs 2048 --name v2t_gpu 2>&1 | grep --line-buffered -v -iE "warn|bfc_allocator|cuda_timer" > runs/rl/v2t_gpu/train.log
echo "EXIT $?" >> runs/rl/v2t_gpu/train.log
