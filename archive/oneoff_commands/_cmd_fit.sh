ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate; cd $ROOT
JAX_PLATFORMS=cpu python sysid/fit_arm.py sysid/logs/20261121_235032_L1
