#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Calm policy, step 2 (docs/plans/calm_policy.md Task 4): star_calm1_s plus motion costs, 10 per metre the cup moves,
# 3.0 per radian it turns, 2 per (m/s)^2 while it holds the ball, ramped in over the first 12M steps; no cushion reward.
# One of three weights (2, 5, 10): the largest that keeps catch >= 84% wins.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_calm_w10_s}   # RUN=<new name> bash launch/train/star_calm_w10_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --lr 1e-4 \
  --aim exact --reward v2 --entropy 1e-3 --effort 10 --rot_effort 3.0 --still 2 --effort_ramp 12_000_000 \
  --restore runs/rl/star_calm1_s/params_best.pkl \
  --envs 4096 --steps 30_000_000 --evals 12 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
