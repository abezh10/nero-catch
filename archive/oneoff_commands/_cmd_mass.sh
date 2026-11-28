ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate
cd $ROOT
python scripts/eval/mass_sweep.py --run v2t_gpu 2>&1 | grep -v -E "^W0|^I0|TfrtCpu"
