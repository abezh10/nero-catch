#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
python design/legacy/optimize.py --run rigid --workers 3 --gens 24 > design/legacy/logs/opt_rigid.out 2>&1 &
python design/legacy/optimize.py --run liner30 --liner 0.3 --workers 2 --gens 20 > design/legacy/logs/opt_liner30.out 2>&1 &
wait
