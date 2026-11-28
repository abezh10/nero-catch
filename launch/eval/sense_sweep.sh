#!/bin/bash
# Options 1 & 2 (CPU): final round-3 system under better calibration / better ball detection, same 1024 throws.
cd /mnt/c/Users/abzhong/nero-catch; source ~/venvs/catch/bin/activate
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
out=design_opt/logs/sense_sweep.out; : > $out
for cd in "1 1" "0.33 1" "0 1" "1 0.5" "1 0" "0.33 0.5" "0 0"; do
  set -- $cd
  r=$(python -u scripts/eval/ceiling_tests.py --catcher star --run star_spec3_s --design runs/star_search/r3_best.json --n 1024 \
      --senses cam --no_reach --calib $1 --det $2 2>&1 | grep '^\[cam')
  echo "calib $1 det $2 : $r" | tee -a $out
done
echo DONE >> $out
