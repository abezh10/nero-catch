ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
cd $ROOT
timeout 900 python scripts/viz/watch_grid.py --run v2t_gpu --video runs/v2t_grid_test.mp4 --seconds 4 2>&1 | grep -E "wrote|loaded|rror"
ffmpeg -loglevel error -y -i runs/v2t_grid_test.mp4 -vf "select=eq(n\,22)" -frames:v 1 runs/v2t_grid_test.png
