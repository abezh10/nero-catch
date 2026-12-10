#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Resume v2t_stereo_v2 (stopped 2026-11-22 at 72.1M steps to disconnect the eGPU) from its last checkpoint,
# same settings, for the remaining ~228M steps. Policy, value network and observation normalizer are restored;
# the optimizer state is not (brax doesn't save it), so expect a brief wobble at the start.
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/v2t_stereo_v2b
python -u -m catch.train_mjx --catcher v2t --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 \
  --restore runs/rl/v2t_stereo_v2/params_000072089600.pkl \
  --envs 4096 --steps 228_000_000 --evals 35 --eval_envs 2048 --name v2t_stereo_v2b > runs/rl/v2t_stereo_v2b/train.log 2>&1
echo "EXIT $?" >> runs/rl/v2t_stereo_v2b/train.log
