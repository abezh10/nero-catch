#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
unset RUN   # each launcher below writes its own run
# hooded catcher first, then the original cup, one at a time (two at once thrash the GPU on Windows)
bash $ROOT/launch/train/v2t_gpu.sh
bash $ROOT/launch/train/v1_gpu.sh
