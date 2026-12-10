#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# REALISTIC BALL CONTACT (--contact stiff). v2t best policy at step 0 under stiff contact: 19.1% (23.0% soft).
# (C) Fair design comparison: continue v2t from the SAME starting point as the v3 fine-tune
# (v2t_stereo_v2b/params_best.pkl) for 150M steps. Compare against v3_stereo_ft's best eval within its first 150M.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-v2t_stereo_v2c_s}   # RUN=<new name> bash launch/train/v2t_stereo_v2c_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher v2t --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --restore runs/rl/v2t_stereo_v2b/params_best.pkl \
  --envs 4096 --steps 150_000_000 --evals 25 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
