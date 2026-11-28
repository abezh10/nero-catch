#!/bin/bash
# Round 3 -> search r3 -> specialist on the r3 winner (log: runs/chain_r3.log)
ROOT=/mnt/c/Users/abzhong/nero-catch; cd $ROOT; source ~/venvs/catch/bin/activate
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
log() { echo "[chain $(date +%H:%M)] $*" >> runs/chain_r3.log; }
bash launch/train/train_gpu_star_sc3_s.sh; log "round 3 done: $(grep EVAL runs/rl/star_sc3_s/train.log | tail -1)"
python -u scripts/design/star_search.py --run star_sc3_s --tag r3 --gens 25 --lam 16 --n 192 --sigma 0.04 \
  --start runs/star_search/r2_best.json 2>&1 | grep --line-buffered -v W112 > runs/star_search/r3.out
log "search r3 done: $(grep HOLDOUT runs/star_search/r3.out | tr '\n' ' ')"
[ -f runs/star_search/r3_best.json ] || { log "no r3_best.json, stopping"; exit 1; }
bash launch/train/train_gpu_star_spec3_s.sh; log "specialist r3 done: $(grep EVAL runs/rl/star_spec3_s/train.log | tail -1)"
log "ALL DONE"
