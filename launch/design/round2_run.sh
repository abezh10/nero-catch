#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Design round 2 (rigid, no liner), scored at 1.5 AND 3 cm aim error (the webcam policy's real accuracy is ~2.5 cm):
#   hoodL  = design/legacy/hooded_catcher.py + retaining lip knobs, from hoodB_2 with a 6 mm lip near the sill
#   rigidE = design/legacy/gen.py family (bowl + inward lip + visor), from rigid_1
# sigma 0.06 = local refinement: at 0.2 every sample of gens 0-2 scored below the start (hoodB_2 0.47/+lip 0.50, rigid_1 0.50)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python -u design/legacy/hood_opt.py --run hoodL2 --start top:hood_hoodB_2 --lip0 6 --lipfrac0 0.9 --errs 1.5 3 --tilts 0 15 30 \
  --sigma 0.06 --workers 6 --gens 30 > design/legacy/logs/hood_hoodL2.out 2>&1 &
python -u design/legacy/optimize.py --run rigidE2 --start rigid_1 --errs 1.5 3 --tilts 0 15 30 \
  --sigma 0.06 --lam 12 --workers 6 --gens 30 > design/legacy/logs/opt_rigidE2.out 2>&1 &
wait
echo "ROUND2 DONE" >> design/legacy/logs/hood_hoodL2.out
