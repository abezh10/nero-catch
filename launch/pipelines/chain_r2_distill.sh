#!/bin/bash
# After round 2 (star_sc2_s) ends: round-2 cup search -> specialist -> teacher -> distillation -> student fine-tune,
# one stage after another on the GPU (log: runs/pipelines/chain_r2_distill.log).
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"; source "$ROOT/.venv/bin/activate"
unset RUN   # each launcher this calls writes its own run
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
log() { echo "[chain $(date +%H:%M)] $*" >> runs/pipelines/chain_r2_distill.log; }
until grep -q "^EXIT" runs/rl/star_sc2_s/train.log; do sleep 60; done
log "round 2 done"
python -u scripts/design/star_search.py --run star_sc2_s --tag r2 --gens 30 --lam 16 --n 192 --sigma 0.06 \
  --start design/star/designs/r1_best.json 2>&1 | grep --line-buffered -v W112 > runs/star_search/r2.out
log "search r2 done: $(grep HOLDOUT runs/star_search/r2.out | tr '\n' ' ')"
[ -f runs/star_search/r2_best.json ] || { log "no r2_best.json, stopping"; exit 1; }
cp runs/star_search/r2_best.json design/star/designs/   # launch/train/ reads the round winners from there
bash launch/train/star_spec_s.sh; log "specialist done: $(grep EVAL runs/rl/star_spec_s/train.log | tail -1)"
bash launch/train/star_teacher_s.sh; log "teacher done: $(grep EVAL runs/rl/star_teacher_s/train.log | tail -1)"
mkdir -p runs/rl/star_student_s
python -u scripts/train/distill.py --teacher runs/rl/star_teacher_s/params_best.pkl --student runs/rl/star_spec_s/params_best.pkl \
  --catcher star --star_code design/star/designs/r2_best.json --cushion 0.5 --name star_student_s \
  2>&1 | grep --line-buffered -v W112 > runs/rl/star_student_s/train.log
log "distill done: $(tail -1 runs/rl/star_student_s/train.log)"
bash launch/train/star_studentft_s.sh; log "student fine-tune done: $(grep EVAL runs/rl/star_studentft_s/train.log | tail -1)"
log "ALL DONE"
