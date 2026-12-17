#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# The calm policy (star_live_s: 87.6% on the exact throws, but 5 speed peaks per catch from 5 Hz command wobble)
# fine-tuned with a low-pass on its velocity command (--act_tau, time constant in s), on top of the arm's own 70 ms
# smoothing. Same settings as star_live_s otherwise. ACT_TAU=0.1 RUN=star_lowpass_slow_s trains the slower filter.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_lowpass_s}   # RUN=<new name> bash launch/train/star_lowpass_s.sh trains into runs/rl/<new name>/ instead
ACT_TAU=${ACT_TAU:-0.05}
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --cushion 0.5 --lr 1e-4 \
  --aim exact --caps 1.0,0.5 --still 20 --live_gaps --act_tau $ACT_TAU --restore runs/rl/star_live_s/params_best.pkl \
  --envs 4096 --steps 16_000_000 --evals 8 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
