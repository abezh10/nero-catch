#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# hoodL3: hoodB_2 + retaining lip, local refinement. The window is frozen at hoodB_2's (sill 0.75, top 0.97 of the
# height): it is really a top opening, and dropping its top edge below ~0.95 roofs the hood over -> catch 0
# (7 of 12 samples in hoodL2 gen 0).
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python -u design/legacy/hood_opt.py --run hoodL3 --start top:hood_hoodB_2 --lip0 6 --lipfrac0 0.9 --errs 1.5 3 --tilts 0 15 30 \
  --freeze opening_sill_at g_open --sigma 0.06 --workers 6 --gens 30 > design/legacy/logs/hood_hoodL3.out 2>&1
echo "HOODL3 DONE" >> design/legacy/logs/hood_hoodL3.out
