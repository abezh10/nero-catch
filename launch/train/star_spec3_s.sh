#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Specialist: ONE star-cup design (round-3 search winner), camera policy, soft-catch (cushion) reward.
# Starts from the round-3 shape-conditioned policy; lower learning rate for a steady fine-tune.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_spec3_s}   # RUN=<new name> bash launch/train/star_spec3_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r3_best.json --cushion 0.5 --lr 1e-4 \
  --restore runs/rl/star_sc3_s/params_best.pkl \
  --envs 4096 --steps 60_000_000 --evals 12 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
