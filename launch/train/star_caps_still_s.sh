#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# CAPS smoothness loss on the policy mean (Mysore et al. 2021): penalises action changes between steps and
# between nearby observations. The cup jitters (action change 0.25 rms per 10 ms step); this targets that.
# star_caps_strong_s (CAPS 1.0, 0.5: 88.0%, peak speed 0.75 m/s) plus a cost on cup speed while it holds the ball
# (--still 20, ten times star_calm_w10_s's, ramped in over 6M steps): it still moves at 0.37 m/s 0.5 s after the catch.
# Starts from its 13.1M checkpoint (on Hugging Face, not in git).
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_caps_still_s}   # RUN=<new name> bash launch/train/star_caps_still_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --cushion 0.5 --lr 1e-4 \
  --aim exact --caps 1.0,0.5 --still 20 --effort_ramp 6_000_000 --restore runs/rl/star_caps_strong_s/params_000013107200.pkl \
  --envs 4096 --steps 30_000_000 --evals 12 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
