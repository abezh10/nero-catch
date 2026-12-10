#!/bin/bash
# Sensing what-ifs (CPU): the final round-3 system with better camera calibration (--calib) and better ball detection
# (--det), on the same 1024 throws. Each scales today's error: 1 = as now, 0.33 = 3x more accurate, 0 = perfect.
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"; source "$ROOT/.venv/bin/activate"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
out=runs/eval/sense_sweep.out; : > $out
for cd in "1 1" "0.33 1" "0 1" "1 0.5" "1 0" "0.33 0.5" "0 0"; do
  set -- $cd
  r=$(python -u scripts/eval/ceiling_tests.py --catcher star --run star_spec3_s --design design/star/designs/r3_best.json --n 1024 \
      --senses cam --no_reach --calib $1 --det $2 2>&1 | grep '^\[cam')
  echo "calib $1 det $2 : $r" | tee -a $out
done
echo DONE >> $out
