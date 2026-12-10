#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Round 3 (rigid, no liner), scored at 1.5 + 3 cm aim error.
#   hoodM  = design/legacy/hooded_catcher.py with the floating-lid fix (hood_gen drops pieces the window cut detaches; the old hood
#            winners only worked because of such a lid), fresh start from the no-roof preset, wider search
#   rigidF = gen.py family from rigidE2_2, new seed, sigma 0.1 (rigidE2 converged at sigma 0.024)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python -u design/legacy/hood_opt.py --run hoodM --start noroof --errs 1.5 3 --tilts 0 15 30 \
  --sigma 0.25 --workers 6 --gens 30 --seed 3 > design/legacy/logs/hood_hoodM.out 2>&1 &
python -u design/legacy/optimize.py --run rigidF --start rigidE2_2 --errs 1.5 3 --tilts 0 15 30 \
  --sigma 0.1 --lam 12 --workers 6 --gens 30 --seed 5 > design/legacy/logs/opt_rigidF.out 2>&1 &
wait
echo "ROUND3 DONE" >> design/legacy/logs/opt_rigidF.out
