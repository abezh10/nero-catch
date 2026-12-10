#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Usage: bash launch/eval/make_videos.sh <run>   -> runs/rl/<run>/best_grid.mp4 and runs/rl/<run>/best_reel.mp4
run=$1
source "$ROOT/.venv/bin/activate"
cd $ROOT
filt() { grep -v -E "^W0|^I0|TfrtCpu|dllPath|IsWddm|macro_block|fork"; }
python scripts/viz/watch_grid.py --run $run --params best --video runs/rl/$run/best_grid.mp4 --seconds 30 2>&1 | filt
python scripts/viz/best_reel.py --run $run --params best --n 5 --video runs/rl/$run/best_reel.mp4 2>&1 | filt
echo "VIDEOS DONE $run"
