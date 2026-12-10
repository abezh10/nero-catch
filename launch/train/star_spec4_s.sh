#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"
# Round-4 specialist: the round-4 (rib) search winner only.
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/star_spec4_s
python -u -m catch.train_mjx --catcher star_rib --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r4_best.json --lr 1e-4 \
  --restore runs/rl/star_sc4_s/params_best.pkl \
  --envs 4096 --steps 40_000_000 --evals 8 --eval_envs 2048 --name star_spec4_s > runs/rl/star_spec4_s/train.log 2>&1
echo "EXIT $?" >> runs/rl/star_spec4_s/train.log
