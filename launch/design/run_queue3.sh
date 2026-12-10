#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
until grep -q BEST design/legacy/logs/opt_compact.out; do sleep 10; done
until grep -q "\[" design/legacy/logs/val_liner30_2_stiff_liner.out 2>/dev/null; do sleep 5; done
python design/legacy/pick.py 4 > design/legacy/logs/pick_final.txt 2>&1
V=design/legacy/validate_final.py
python $V compact_1 compact_1 --contact stiff > design/legacy/logs/val_compact_1_stiff.out 2>&1 &
python $V compact_1b compact_1 --contact base > design/legacy/logs/val_compact_1_base.out 2>&1 &
python $V compact_2 compact_2 --contact stiff --errs 1.5 > design/legacy/logs/val_compact_2_stiff.out 2>&1 &
python $V compact_3 compact_3 --contact stiff --errs 1.5 > design/legacy/logs/val_compact_3_stiff.out 2>&1 &
wait
