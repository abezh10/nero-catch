#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Co-design round 2: shape-conditioned policy on designs NEAR the round-1 search winner (spread 0.08), plus the
# soft-catch ("cushion") reward: holding the ball was the biggest ceiling-test gap (sticky cup 86-94% vs 68%).
# Starts from round 1 (26M). Same realism: 2 x 60 fps webcams, Magnus spin, spin-aware tracker, stiff contact.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_sc2_s}   # RUN=<new name> bash launch/train/star_sc2_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_spread 0.08 --star_center design/star/designs/r1_best.json --cushion 0.5 \
  --restore runs/rl/star_sc1_s/params_000026214400.pkl \
  --envs 4096 --steps 60_000_000 --evals 12 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
