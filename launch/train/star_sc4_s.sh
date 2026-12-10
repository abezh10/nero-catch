#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"
# Round 4 (ribs): shape-conditioned policy over walls near the round-3 winner (spread 0.05) x random internal ribs
# (catch/star_cup.py, catcher star_rib, 69-number code). Starts from the round-3 specialist (obs padded 127 -> 139).
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_sc4_s}   # RUN=<new name> bash launch/train/star_sc4_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star_rib --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_spread 0.05 --star_center design/star/designs/r3_best.json --lr 1e-4 \
  --restore runs/rl/star_spec3_s/params_best.pkl \
  --envs 4096 --steps 40_000_000 --evals 8 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
