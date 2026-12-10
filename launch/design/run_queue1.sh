#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT/design/legacy
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
until grep -q "\[" logs/val_rigid_1_base.out 2>/dev/null; do sleep 5; done
mv logs/val_rigid_1_stiff.out logs/val_rigid_3_stiff.out; mv logs/val_rigid_1_base.out logs/val_rigid_3_base.out
mv logs/val_rigid_1_stiff_None.json logs/val_rigid_3_stiff_None.json; mv logs/val_rigid_1_base_None.json logs/val_rigid_3_base_None.json
cd $ROOT
python design/legacy/validate_final.py rigid_1 rigid_1 --contact stiff > design/legacy/logs/val_rigid_1_stiff.out 2>&1
python design/legacy/validate_final.py rigid_1 rigid_1 --contact base > design/legacy/logs/val_rigid_1_base.out 2>&1
python design/legacy/validate_final.py rigid_2 rigid_2 --contact stiff --errs 1.5 > design/legacy/logs/val_rigid_2_stiff.out 2>&1
python design/legacy/validate_final.py rigid_4 rigid_4 --contact stiff --errs 1.5 > design/legacy/logs/val_rigid_4_stiff.out 2>&1
