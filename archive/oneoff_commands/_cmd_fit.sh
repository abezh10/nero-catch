ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
JAX_PLATFORMS=cpu python rig/arm/fit_arm.py rig/arm/logs/20261121_235032_L1
