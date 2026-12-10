#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Co-design round 3: designs near the round-2 winner (spread 0.05), starting from the round-2 specialist (85.6%).
# The remaining camera-policy failures are balls that never get inside (aim/sensing): let the shape absorb them.
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/star_sc3_s
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_spread 0.05 --star_center design/star/designs/r2_best.json --cushion 0.5 --lr 1e-4 \
  --restore runs/rl/star_spec_s/params_best.pkl \
  --envs 4096 --steps 40_000_000 --evals 8 --eval_envs 2048 --name star_sc3_s > runs/rl/star_sc3_s/train.log 2>&1
echo "EXIT $?" >> runs/rl/star_sc3_s/train.log
