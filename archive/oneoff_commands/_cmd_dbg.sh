ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate
cd $ROOT
python runs/_sweep_v2.py 2>&1 | grep --line-buffered -v -E "^W0|^I0|TfrtCpu"
