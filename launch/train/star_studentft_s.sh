#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Final: PPO fine-tune of the distilled student (camera policy) on the specialist design.
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/star_studentft_s
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r2_best.json --cushion 0.5 --lr 1e-4 \
  --restore runs/rl/star_student_s/params_best.pkl \
  --envs 4096 --steps 40_000_000 --evals 8 --eval_envs 2048 --name star_studentft_s > runs/rl/star_studentft_s/train.log 2>&1
echo "EXIT $?" >> runs/rl/star_studentft_s/train.log
