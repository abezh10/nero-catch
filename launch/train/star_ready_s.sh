#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# The calm policy (star_live_s) fine-tuned to start, and wait for the throw, in the median catch pose
# (models/catch_ready_pose.json) instead of Q_READY, which is ~1 rad from where the arm catches in j3, j4 and j6.
# Same settings as star_live_s otherwise (live gaps with the fixed camera timing).
# READY= RUN=star_livefix_s trains the control: the same fine-tune from the old ready pose. RUN=star_ready_long_s
# RESTORE=runs/rl/star_ready_s/params_best.pkl STEPS=24_000_000 continued it. EXTRA adds training flags:
# RUN=star_ready_give_s RESTORE=runs/rl/star_ready_long_s/params_best.pkl EXTRA="--cushion_mode give" adds the give reward.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_ready_s}   # RUN=<new name> bash launch/train/star_ready_s.sh trains into runs/rl/<new name>/ instead
READY=${READY-models/catch_ready_pose.json}
RESTORE=${RESTORE:-runs/rl/star_live_s/params_best.pkl}; STEPS=${STEPS:-16_000_000}
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --cushion 0.5 --lr 1e-4 \
  --aim exact --caps 1.0,0.5 --still 20 --live_gaps ${READY:+--ready_pose $READY} --restore $RESTORE $EXTRA \
  --envs 4096 --steps $STEPS --evals 8 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
