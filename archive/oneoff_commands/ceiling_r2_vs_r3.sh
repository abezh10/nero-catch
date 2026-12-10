ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
for d in r2_best r3_best; do echo "== $d with round-3 policy"; JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -u scripts/eval/ceiling_tests.py --run star_sc3_s --catcher star --design runs/star_search/$d.json --senses cam --n 1024 --no_reach 2>&1 | grep -v "W112\|Warning\|warn("; done
