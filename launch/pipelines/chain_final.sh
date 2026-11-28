#!/bin/bash
# Remaining co-design pipeline, one stage after another on the GPU (log: runs/chain_final.log).
ROOT=/mnt/c/Users/abzhong/nero-catch; cd $ROOT; source ~/venvs/catch/bin/activate
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
log() { echo "[chain $(date +%H:%M)] $*" >> runs/chain_final.log; }
until grep -q "^EXIT" runs/rl/star_sc2_s/train.log; do sleep 60; done
log "round 2 done"
python -u scripts/design/star_search.py --run star_sc2_s --tag r2 --gens 30 --lam 16 --n 192 --sigma 0.06 \
  --start runs/star_search/r1_best.json 2>&1 | grep --line-buffered -v W112 > runs/star_search/r2.out
log "search r2 done: $(grep HOLDOUT runs/star_search/r2.out | tr '\n' ' ')"
[ -f runs/star_search/r2_best.json ] || { log "no r2_best.json, stopping"; exit 1; }
bash launch/train/train_gpu_star_spec_s.sh; log "specialist done: $(grep EVAL runs/rl/star_spec_s/train.log | tail -1)"
bash launch/train/train_gpu_star_teacher_s.sh; log "teacher done: $(grep EVAL runs/rl/star_teacher_s/train.log | tail -1)"
python -u scripts/train/distill.py --teacher runs/rl/star_teacher_s/params_best.pkl --student runs/rl/star_spec_s/params_best.pkl \
  --catcher star --star_code runs/star_search/r2_best.json --cushion 0.5 --name star_student_s \
  2>&1 | grep --line-buffered -v W112 > runs/rl/star_student_s.log
log "distill done: $(tail -1 runs/rl/star_student_s.log)"
bash launch/train/train_gpu_star_studentft_s.sh; log "student fine-tune done: $(grep EVAL runs/rl/star_studentft_s/train.log | tail -1)"
log "ALL DONE"
