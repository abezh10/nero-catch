ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
cd $ROOT
python models/build_model.py 2>&1 | grep -E "wrote|catcher:"
MUJOCO_GL=egl python scripts/viz/watch_throws.py --video runs/toss.mp4 --n 6 2>&1 | grep -v -i warn
