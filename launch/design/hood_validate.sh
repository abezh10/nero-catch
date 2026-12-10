#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Held-out validation of the hood optimizer's top designs vs baselines (same protocol as validate_final.py:
# throws seed 99, n=60, aim errors seed 321; tilt -15..60, aim -20/0/20 mm, aim error 0/1.5/3 cm; realistic contact).
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python -u design/legacy/hood_pick.py --k 3 || exit 1
T="--tilts -15 0 15 30 45 60"
for s in design/legacy/gen/scene_hood_hood[AB]_[0-9].xml; do
  n=$(basename $s .xml); n=${n#scene_}
  python -u design/legacy/validate_final.py hv_$n ${s} $T > design/legacy/logs/hv_$n.out 2>&1 &
done
python -u design/legacy/validate_final.py hv_rigid_1 models/scene_r1.xml $T > design/legacy/logs/hv_rigid_1.out 2>&1 &
python -u design/legacy/validate_final.py hv_v2t models/scene_v2t.xml $T > design/legacy/logs/hv_v2t.out 2>&1 &
python -u design/legacy/validate_final.py hv_v3 models/scene_v3.xml $T > design/legacy/logs/hv_v3.out 2>&1 &
wait
grep -h "err 1.5" design/legacy/logs/hv_*.out
echo "HOOD VALIDATE DONE"
