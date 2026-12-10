ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
for c in 0 0.33; do echo "== calib $c"; JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -u scripts/eval/ceiling_tests.py --calib $c --senses cam --n 1024 --no_reach --tag e2_calib$c 2>&1 | grep -v "W112\|Warning\|warn("; done
