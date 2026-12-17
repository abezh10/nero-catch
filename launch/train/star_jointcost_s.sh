#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# The calm policy (star_live_s: 87.6% on the exact throws, 5 speed peaks per catch) fine-tuned with a 10x joint-speed
# cost (--joint_vel_cost, per (rad/s)^2 per step; default 0.0005). Its speed peaks come from large joint swings that
# reverse mid-move and mostly cancel at the cup, which the cup-based motion costs don't see. Same settings as
# star_live_s otherwise (live gaps with the fixed camera timing). JOINT_COST=0.02 RUN=star_jointcost_high_s: 40x.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_jointcost_s}   # RUN=<new name> bash launch/train/star_jointcost_s.sh trains into runs/rl/<new name>/ instead
JOINT_COST=${JOINT_COST:-0.005}
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --cushion 0.5 --lr 1e-4 \
  --aim exact --caps 1.0,0.5 --still 20 --live_gaps --joint_vel_cost $JOINT_COST --restore runs/rl/star_live_s/params_best.pkl \
  --envs 4096 --steps 16_000_000 --evals 8 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
