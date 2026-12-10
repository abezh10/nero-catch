#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Held-out static test of catcher h1 (hoodB_2) with a soft liner: ball-wall restitution 0.3 instead of ~0.75, geometry unchanged (liner thickness not modeled), same protocol as hood_validate.sh.
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
T="--tilts -15 0 15 30 45 60"
python -u design/legacy/validate_final.py hv_h1_liner models/scene_h1.xml $T --liner 0.3 > design/legacy/logs/hv_h1_liner.out 2>&1 &
python -u design/legacy/validate_final.py hv_h1_rigid models/scene_h1.xml $T > design/legacy/logs/hv_h1_rigid.out 2>&1 &
wait
grep -h "err 1.5" design/legacy/logs/hv_h1_liner.out design/legacy/logs/hv_h1_rigid.out
echo "LINER CHECK DONE"
