#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
python design/legacy/pipeline_check.py rigid_1 200 > design/legacy/logs/pipe_rigid_1.out 2>&1
python design/legacy/validate_final.py rigid_1_kmeans design/legacy/gen/scene_rigid_1_kmeans.xml --contact stiff --errs 0 1.5 >> design/legacy/logs/pipe_rigid_1.out 2>&1
