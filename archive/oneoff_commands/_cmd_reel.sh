ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
cd $ROOT
python scripts/viz/best_reel.py "$@" 2>&1 | grep -v -E "^W0|^I0|TfrtCpu|dllPath|IsWddm|macro_block|fork"
