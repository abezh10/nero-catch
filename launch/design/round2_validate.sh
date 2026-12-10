#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Held-out validation (validate_final.py protocol: throws seed 99, n=60, aim errors seed 321, tilt -15..60, aim -20/0/20 mm,
# aim error 0/1.5/3 cm, realistic contact) of a round-2 run's top 3.  Usage: round2_validate.sh <run> [<run> ...]
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python -u design/legacy/round2_pick.py "$@" --k 3 || exit 1
for run in "$@"; do for i in 1 2 3; do
  python -u design/legacy/validate_final.py hv_${run}_$i design/legacy/gen/scene_${run}_$i.xml --tilts -15 0 15 30 45 60 \
    > design/legacy/logs/hv_${run}_$i.out 2>&1 &
done; done
wait
echo "ROUND2 VALIDATE DONE $*"
