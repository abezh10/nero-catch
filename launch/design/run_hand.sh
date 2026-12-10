#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
mkdir -p design/legacy/logs
run() { python design/legacy/hand.py "$@" > design/legacy/logs/hand_$1_$2_$3.txt 2>&1; }
run v3 stiff none & run v2t stiff none & run v3like stiff none & run v2like stiff none & run v3like base none & run open_deep stiff none &
wait
run open_lip stiff none & run hood_open stiff none & run hood_lip stiff none & run v3like_noroof stiff none & run v2t stiff 0.3 & run hood_open stiff 0.3 &
wait
