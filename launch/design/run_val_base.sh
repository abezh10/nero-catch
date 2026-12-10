#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
for d in v2t v3; do
  python design/legacy/validate_final.py $d models/scene_$d.xml --contact stiff > design/legacy/logs/val_${d}_stiff.out 2>&1
  python design/legacy/validate_final.py $d models/scene_$d.xml --contact base > design/legacy/logs/val_${d}_base.out 2>&1
done
