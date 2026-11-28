ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate
cd $ROOT
python scripts/viz/watch_grid.py --run v2t_gpu --params best --video runs/v2t_gpu_best_grid.mp4 --seconds 30 2>&1 | grep -v -E "^W0|^I0|TfrtCpu"
