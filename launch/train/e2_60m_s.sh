#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# e2 catcher, target hardware: 2 x 60 fps 1080p webcams. Realistic spin (Magnus: push = spin x velocity) and the
# spin-aware 9-state tracker (estimates the spin vector from the path's curve), tuned with scripts/eval/tracker_bench.py.
# Starts from e2_stereo_ft_s best (43.0% at 30 fps, old tracker); same policy at 60 fps + new tracker, untrained: ~62%.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-e2_60m_s}   # RUN=<new name> bash launch/train/e2_60m_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher e2 --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus \
  --restore runs/rl/e2_stereo_ft_s/params_000052428800.pkl \
  --envs 4096 --steps 120_000_000 --evals 25 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
