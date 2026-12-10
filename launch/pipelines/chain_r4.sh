#!/bin/bash
# Round 4 (ribs) -> search r4 -> specialist -> head-to-head vs round 3 (log: runs/pipelines/chain_r4.log)
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"; source "$ROOT/.venv/bin/activate"
unset RUN   # each launcher this calls writes its own run
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
log() { echo "[chain $(date +%H:%M)] $*" >> runs/pipelines/chain_r4.log; }
log "start"
bash launch/train/star_sc4_s.sh; log "round 4 done: $(grep EVAL runs/rl/star_sc4_s/train.log | tail -1)"
python -u scripts/design/star_search.py --catcher star_rib --run star_sc4_s --tag r4 --gens 30 --lam 16 --n 192 --sigma 0.04 --rib_scale 4 \
  --start design/star/designs/r3_best.json 2>&1 | grep --line-buffered -v W112 > runs/star_search/r4.out
log "search r4 done: $(grep HOLDOUT runs/star_search/r4.out | tr '\n' ' ')"
[ -f runs/star_search/r4_best.json ] || { log "no r4_best.json, stopping"; exit 1; }
cp runs/star_search/r4_best.json design/star/designs/   # launch/train/ reads the round winners from there
bash launch/train/star_spec4_s.sh; log "specialist r4 done: $(grep EVAL runs/rl/star_spec4_s/train.log | tail -1)"
for c in "star star_spec3_s design/star/designs/r3_best.json" "star_rib star_spec4_s design/star/designs/r4_best.json"; do
  set -- $c
  python -u scripts/eval/ceiling_tests.py --catcher $1 --run $2 --design $3 --n 2048 --senses cam --no_reach 2>&1 | grep -v W112 >> runs/eval/r3_vs_r4.out
done
log "head-to-head: $(grep '\[cam' runs/eval/r3_vs_r4.out | tr '\n' ' ')"
log "ALL DONE"
