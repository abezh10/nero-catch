#!/bin/bash
# Round 3 -> search r3 -> specialist on the r3 winner (log: runs/pipelines/chain_r3.log)
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"; source "$ROOT/.venv/bin/activate"
unset RUN   # each launcher this calls writes its own run
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
log() { echo "[chain $(date +%H:%M)] $*" >> runs/pipelines/chain_r3.log; }
bash launch/train/star_sc3_s.sh; log "round 3 done: $(grep EVAL runs/rl/star_sc3_s/train.log | tail -1)"
python -u scripts/design/star_search.py --run star_sc3_s --tag r3 --gens 25 --lam 16 --n 192 --sigma 0.04 \
  --start design/star/designs/r2_best.json 2>&1 | grep --line-buffered -v W112 > runs/star_search/r3.out
log "search r3 done: $(grep HOLDOUT runs/star_search/r3.out | tr '\n' ' ')"
[ -f runs/star_search/r3_best.json ] || { log "no r3_best.json, stopping"; exit 1; }
cp runs/star_search/r3_best.json design/star/designs/   # launch/train/ reads the round winners from there
bash launch/train/star_spec3_s.sh; log "specialist r3 done: $(grep EVAL runs/rl/star_spec3_s/train.log | tail -1)"
log "ALL DONE"
