#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# e2 = round-2 rigid winner rigidE2_2 (design/legacy/gen.py family; printable single solid design/legacy/stl/catcher_rigidE2_2_mm_merged.stl).
# Held-out static catch 0.79 / 0.57 / 0.36 at 0 / 1.5 / 3 cm aim error (rigid_1 0.76 / 0.52 / 0.31, v2t 0.40 / 0.29 / 0.18).
# Replaces the h1/h1c hood runs: the hood designs relied on a dome 'lid' that the window cut detaches from the part.
# Starts from run C's final policy (v2t, realistic contact, 31.4%).
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-e2_stereo_ft_s}   # RUN=<new name> bash launch/train/e2_stereo_ft_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher e2 --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --restore runs/rl/v2t_stereo_v2c_s_r/params_best.pkl \
  --envs 4096 --steps 150_000_000 --evals 25 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
