#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Resume hoodA/hoodB after an interruption: replays the jsonl logs (deterministic CMA) and continues to gen 35.
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
python -u design/legacy/hood_opt.py --run hoodA --start noroof --seed 0 --workers 6 --gens 35 --resume >> design/legacy/logs/hood_hoodA.out 2>&1 &
python -u design/legacy/hood_opt.py --run hoodB --start default --seed 1 --workers 6 --gens 35 --resume >> design/legacy/logs/hood_hoodB.out 2>&1 &
wait
echo "HOOD OPT DONE" >> design/legacy/logs/hood_hoodA.out
