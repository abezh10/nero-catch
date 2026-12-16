#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Residual policy on the catch planner (calm-policy plan, approach B): the planner picks the catch pose and moves
# there in one arc; a fresh policy adds at most +-0.25 on top, starting at zero with exploration noise 0.05, and
# pays 0.05 |residual|^2 per step. Low entropy cost so the noise stays small. Same throws and settings as star_aim_s.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_plan_s}   # RUN=<new name> bash launch/train/star_plan_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --cushion 0.5 --lr 3e-4 \
  --aim exact --control planner --residual_scale 0.25 --residual_penalty 0.05 --entropy 1e-3 \
  --envs 4096 --steps 30_000_000 --evals 12 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
