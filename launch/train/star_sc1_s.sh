#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Co-design round 1: shape-conditioned policy on the from-scratch "star cup" family (catch/star_cup.py).
# Every throw gets a random design from the broad prior (57-number code, the policy sees it).
# Arm skills reused: starts from the 60 fps e2 policy (e2_60m_s best); the 57 new inputs start at zero weight.
# 60 fps webcams, Magnus spin, spin-aware tracker, realistic contact.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_sc1_s}   # RUN=<new name> bash launch/train/star_sc1_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_spread 0.25 \
  --restore runs/rl/e2_60m_s/params_best.pkl \
  --envs 4096 --steps 150_000_000 --evals 30 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
