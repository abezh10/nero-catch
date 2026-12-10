#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# What-if: the round-3 specialist with 3x more accurate camera calibration (calib 0.33: +-0.05 deg, +-3 mm,
# focal +-0.17%, timing +-1 ms) -- what a better multi-pose arm-target calibration routine would buy.
# Conditional result (requires that routine on the real rig), not the headline number.
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
until grep -q "^EXIT" runs/rl/star_spec3_s/train.log 2>/dev/null; do sleep 60; done
mkdir -p runs/rl/star_spec3_cal_s
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --cushion 0.5 --lr 1e-4 --calib 0.33 \
  --restore runs/rl/star_spec3_s/params_best.pkl \
  --envs 4096 --steps 30_000_000 --evals 6 --eval_envs 2048 --name star_spec3_cal_s > runs/rl/star_spec3_cal_s/train.log 2>&1
echo "EXIT $?" >> runs/rl/star_spec3_cal_s/train.log
