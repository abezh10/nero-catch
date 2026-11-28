#!/bin/bash
# Round 4 (ribs) -> search r4 -> specialist -> head-to-head vs round 3 (log: runs/chain_r4.log)
ROOT=/mnt/c/Users/abzhong/nero-catch; cd $ROOT; source ~/venvs/catch/bin/activate
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
log() { echo "[chain $(date +%H:%M)] $*" >> runs/chain_r4.log; }
log "start"
bash launch/train/train_gpu_star_sc4_s.sh; log "round 4 done: $(grep EVAL runs/rl/star_sc4_s/train.log | tail -1)"
python -u scripts/design/star_search.py --catcher star_rib --run star_sc4_s --tag r4 --gens 30 --lam 16 --n 192 --sigma 0.04 --rib_scale 4 \
  --start runs/star_search/r3_best.json 2>&1 | grep --line-buffered -v W112 > runs/star_search/r4.out
log "search r4 done: $(grep HOLDOUT runs/star_search/r4.out | tr '\n' ' ')"
[ -f runs/star_search/r4_best.json ] || { log "no r4_best.json, stopping"; exit 1; }
bash launch/train/train_gpu_star_spec4_s.sh; log "specialist r4 done: $(grep EVAL runs/rl/star_spec4_s/train.log | tail -1)"
for c in "star star_spec3_s runs/star_search/r3_best.json" "star_rib star_spec4_s runs/star_search/r4_best.json"; do
  set -- $c
  python -u scripts/eval/ceiling_tests.py --catcher $1 --run $2 --design $3 --n 2048 --senses cam --no_reach 2>&1 | grep -v W112 >> design_opt/logs/r3_vs_r4.out
done
log "head-to-head: $(grep '\[cam' design_opt/logs/r3_vs_r4.out | tr '\n' ' ')"
log "ALL DONE"
