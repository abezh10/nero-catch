#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
python design/legacy/validate_final.py r1 rigid_1 --contact stiff --errs 1.5 > design/legacy/logs/lw_r1_none.out 2>&1
python design/legacy/validate_final.py r1_all rigid_1 --contact stiff --liner 0.3 --errs 1.5 > design/legacy/logs/lw_r1_all.out 2>&1
python design/legacy/validate_final.py r1_bowl rigid_1 --contact stiff --liner 0.3 --liner_prefix cup_col_bowl --errs 1.5 > design/legacy/logs/lw_r1_bowl.out 2>&1
python design/legacy/validate_final.py r1_floor rigid_1 --contact stiff --liner 0.3 --liner_prefix cup_col_floor --errs 1.5 > design/legacy/logs/lw_r1_floor.out 2>&1
