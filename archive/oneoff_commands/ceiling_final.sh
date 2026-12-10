ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
echo "== FINAL star round-3 cup + round-3 specialist"; python -u scripts/eval/ceiling_tests.py --run star_spec3_s --catcher star --design runs/star_search/r3_best.json --senses cam --n 2048 --no_reach 2>&1 | grep -v "W112\|Warning\|warn("
echo "== BASELINE e2 + e2_60m_s"; python -u scripts/eval/ceiling_tests.py --run e2_60m_s --catcher e2 --senses cam --n 2048 --no_reach 2>&1 | grep -v "W112\|Warning\|warn("
python scripts/viz/star_reel.py --run star_spec3_s --designs runs/star_search/r3_best.json --names final_round3 --n 10 --seed 21 --video runs/star_search/final_reel.mp4 2>&1 | grep -v "W112\|Warning\|warn(\|_fork_exec"
