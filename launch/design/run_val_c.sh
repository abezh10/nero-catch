#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
# usage: run_val_c.sh key [key...]   full held-out grid, stiff + base contact
for k in "$@"; do
  python design/legacy/validate_final.py $k $k --contact stiff > design/legacy/logs/val_${k}_stiff.out 2>&1
  python design/legacy/validate_final.py $k $k --contact base > design/legacy/logs/val_${k}_base.out 2>&1
done
