#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
python design/legacy/fasteval.py --scene models/scene_v3.xml --n 60 --tilt 0 20 40 --mode fast > design/legacy/logs/logs_val_fast_v3.txt 2>&1 &
python design/legacy/fasteval.py --scene models/scene_v3.xml --n 60 --tilt 0 20 40 --mode full > design/legacy/logs/logs_val_full_v3.txt 2>&1 &
python scripts/physics/catcher_test.py --scene models/scene_v3.xml --n 60 --tilt 0 20 40 --aim 0 > design/legacy/logs/logs_val_ct_v3.txt 2>&1 &
python design/legacy/fasteval.py --scene models/scene_v2t.xml --n 60 --tilt 0 20 40 --mode fast > design/legacy/logs/logs_val_fast_v2t.txt 2>&1 &
python design/legacy/fasteval.py --scene models/scene_v2t.xml --n 60 --tilt 0 20 40 --mode full > design/legacy/logs/logs_val_full_v2t.txt 2>&1 &
wait
