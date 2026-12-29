#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# star_live8a_s fine-tuned with the ball's bounce drawn from drop-test COR 0.65-0.85 (--ball_damp 0.46,1.92) instead of
# 0.74-0.78, so it copes with a livelier ball than the nominal 0.758. Same settings as star_live8a_s otherwise.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_bounce8a_s}   # RUN=<new name> bash launch/train/star_live8a_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r8a_best.json --star_print thin --cushion 0.5 \
  --lr 1e-4 --aim exact --caps 1.0,0.5 --still 20 --live_gaps --ball_damp 0.46,1.92 --restore runs/rl/star_live8a_s/params_best.pkl \
  --envs 4096 --steps 24_000_000 --evals 8 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
