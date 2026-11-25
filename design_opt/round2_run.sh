#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}"   # project root (override with NERO_ROOT)
# Design round 2 (rigid, no liner), scored at 1.5 AND 3 cm aim error (the webcam policy's real accuracy is ~2.5 cm):
#   hoodL  = tools/hooded_catcher.py + retaining lip knobs, from hoodB_2 with a 6 mm lip near the sill
#   rigidE = design_opt/gen.py family (bowl + inward lip + visor), from rigid_1
source ~/venvs/catch/bin/activate; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python -u design_opt/hood_opt.py --run hoodL --start top:hood_hoodB_2 --lip0 6 --lipfrac0 0.9 --errs 1.5 3 --tilts 0 15 30 \
  --sigma 0.2 --workers 6 --gens 30 > design_opt/logs/hood_hoodL.out 2>&1 &
python -u design_opt/optimize.py --run rigidE --start rigid_1 --errs 1.5 3 --tilts 0 15 30 \
  --sigma 0.2 --lam 12 --workers 6 --gens 30 > design_opt/logs/opt_rigidE.out 2>&1 &
wait
echo "ROUND2 DONE" >> design_opt/logs/hood_hoodL.out
