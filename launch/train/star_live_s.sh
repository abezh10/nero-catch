#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# The calm policy (star_caps_still_s, 88.0% on the exact throws) fine-tuned with --live_gaps: the real loop's timing
# and dropouts (0-1 s wait before release, no ball inputs before the first detection, 5% never-seen and 3% lost
# throws, 8-12 ms control periods, joint feedback one step old, command delay 0-3 steps). Same settings otherwise;
# the hold-still cost needs no ramp, the parent already learned it.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_live_s}   # RUN=<new name> bash launch/train/star_live_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --cushion 0.5 --lr 1e-4 \
  --aim exact --caps 1.0,0.5 --still 20 --live_gaps --restore runs/rl/star_caps_still_s/params_best.pkl \
  --envs 4096 --steps 24_000_000 --evals 8 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
