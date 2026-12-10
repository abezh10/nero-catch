#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
until grep -q BEST design/legacy/logs/opt_liner30.out; do sleep 10; done
until grep -q "\[" design/legacy/logs/val_rigid_4_stiff.out 2>/dev/null; do sleep 5; done
python design/legacy/pick.py 4 > design/legacy/logs/pick_after_liner.txt 2>&1
V=design/legacy/validate_final.py
python $V liner30_1 liner30_1 --contact stiff --liner 0.3 > design/legacy/logs/val_liner30_1_stiff_liner.out 2>&1 &
python $V liner30_2 liner30_2 --contact stiff --liner 0.3 --errs 1.5 > design/legacy/logs/val_liner30_2_stiff_liner.out 2>&1 &
wait
python $V liner30_1r liner30_1 --contact stiff --errs 1.5 > design/legacy/logs/val_liner30_1_stiff_rigid.out 2>&1 &
python $V v2t_liner models/scene_v2t.xml --contact stiff --liner 0.3 --errs 0 3 > design/legacy/logs/val_v2t_stiff_liner_e03.out 2>&1 &
wait
