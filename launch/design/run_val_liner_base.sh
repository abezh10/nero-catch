#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
for d in v2t v3; do
  python design/legacy/validate_final.py $d models/scene_$d.xml --contact stiff --liner 0.3 --errs 1.5 > design/legacy/logs/val_${d}_stiff_liner.out 2>&1
done
