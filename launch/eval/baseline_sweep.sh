#!/bin/bash
# Wider stereo baseline: final round-3 system, same 1024 throws as sense_sweep, cameras aimed at (0.9, 0).
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"; source "$ROOT/.venv/bin/activate"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
out=runs/eval/baseline_sweep.out; : > $out
run() {  # half-baseline, calib, det
  r=$(python -u scripts/eval/ceiling_tests.py --catcher star --run star_spec3_s --design design/star/designs/r3_best.json --n 1024 \
      --senses cam --no_reach --cam_y $1 --calib $2 --det $3 2>&1 | grep '^\[cam')
  echo "baseline $(echo "2*$1" | bc) m calib $2 det $3 : $r" | tee -a $out
}
for y in 0.6 0.9 1.2 1.5; do run $y 1 1 & run $y 0.33 0.5 & wait; done
echo DONE >> $out
