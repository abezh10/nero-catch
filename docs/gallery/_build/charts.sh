#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT; JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python docs/gallery/_build/make_charts.py
