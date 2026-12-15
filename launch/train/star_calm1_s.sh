#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Calm policy, step 1 (docs/plans/calm_policy.md Task 3): throws that really reach the target box (--aim exact),
# a drag-aware meeting point + its uncertainty as inputs (--obs v3), shaping against the ball's true path (--reward v2)
# and less exploration noise (--entropy 1e-3).
# Starts from the current best (star_spec3_s); the 6 new obs v3 inputs start with zero weight.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_calm1_s}   # RUN=<new name> bash launch/train/star_calm1_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --cushion 0.5 --lr 1e-4 \
  --aim exact --reward v2 --entropy 1e-3 --restore runs/rl/star_spec3_s/params_best.pkl \
  --envs 4096 --steps 30_000_000 --evals 12 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
