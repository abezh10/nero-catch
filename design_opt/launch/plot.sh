ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate; cd $ROOT
python design_opt/plot_designs.py "$@"
