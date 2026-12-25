#!/bin/bash
# A wider co-design round N on loft cups, to see whether a better cup exists farther from START than earlier rounds looked:
#   1. a shape-conditioned policy trained on designs SPREAD around START (0.12, 2.4x round 6's), so it can judge them;
#   2. four cup searches with twice round 6's step size: from START (a) and from three random printable designs JITTER
#      away from it (b, c, d), so they explore separate regions;
#   3. specialists on the two best winners and, as the fair control, on START itself: all from the same policy with the
#      same SPEC_STEPS, so START's long training history doesn't decide the comparison;
#   4. all three on the same 2048 throws, each winner paired against the control.
#   OBS=v3 AIM=exact TRAIN_EXTRA="--caps 1.0,0.5" bash launch/pipelines/wide_round.sh 7
# From the environment: START (design/star/designs/r3_loft.json), POLICY (runs/rl/star_sc6_s/params_best.pkl), SPREAD,
# JITTER, SIGMA (0.08), SPEC_STEPS (20M), OBS (v3), AIM (exact), PRINT (normal: cup mass as printed with the normal
# wall; thin: with the thin wall; catch/star_cup.py PRINT_FIT), TRAIN_EXTRA. About 4.5 h on the RTX 5070 Ti.
# Writes runs/rl/star_sc<N>_s/, runs/star_search/r<N>{a,b,c,d}*, design/star/designs/r<N>{a,b,c,d}_best.json,
# runs/rl/star_spec<N>{x}_s/ (x = a winner's letter) and star_spec<N>_start_s/, runs/eval/r<N>_wide.out.
# Log: runs/pipelines/chain_r<N>.log.
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"; source "$ROOT/.venv/bin/activate"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
N=${1:?usage: wide_round.sh N}
START=${START:-design/star/designs/r3_loft.json}; POLICY=${POLICY:-runs/rl/star_sc6_s/params_best.pkl}
SPREAD=${SPREAD:-0.12}; JITTER=${JITTER:-0.12}; SIGMA=${SIGMA:-0.08}; SPEC_STEPS=${SPEC_STEPS:-20_000_000}
OBS=${OBS:-v3}; AIM=${AIM:-exact}; PRINT=${PRINT:-normal}
SC=star_sc${N}_s; OUT=runs/eval/r${N}_wide.out
for p in runs/rl/$SC runs/star_search/r${N}a.out $OUT; do
  [ -e "$p" ] && { echo "$p already exists: pick another round number"; exit 1; }
done
[ -f "$START" ] && [ -f "$POLICY" ] || { echo "missing $START or $POLICY"; exit 1; }
log() { echo "[wide r$N $(date +%H:%M)] $*" >> runs/pipelines/chain_r$N.log; }
TRAIN="python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs $OBS
  --contact stiff --fps 60 --spin_model magnus --tracker magnus --cushion 0.5 --lr 1e-4 --envs 4096 --eval_envs 2048
  --aim $AIM --star_family loft --star_print $PRINT $TRAIN_EXTRA"

log "start: loft designs near $START (spread $SPREAD), policy $POLICY, search sigma $SIGMA, starts jittered $JITTER, $PRINT print"
mkdir -p runs/rl/$SC
$TRAIN --star_spread $SPREAD --star_center $START --restore $POLICY --steps 40_000_000 --evals 8 --name $SC \
  > runs/rl/$SC/train.log 2>&1
echo "EXIT $?" >> runs/rl/$SC/train.log
log "shape-conditioned policy done: $(grep EVAL runs/rl/$SC/train.log | tail -1)"

for s in a b c d; do
  J=$([ $s = a ] && echo 0 || echo $JITTER)
  python -u scripts/design/star_search.py --run $SC --params runs/rl/$SC/params_best.pkl --tag r$N$s --gens 25 --lam 16 \
    --n 192 --sigma $SIGMA --start $START --jitter $J --seed $(( $(printf %d "'$s") - 96 )) --family loft --obs $OBS \
    --aim $AIM --print $PRINT 2>&1 | grep --line-buffered -v W112 > runs/star_search/r$N$s.out
  [ -f runs/star_search/r$N${s}_best.json ] && cp runs/star_search/r$N${s}_best.json design/star/designs/
  log "search $s done: $(grep -E 'start:|HOLDOUT .*catch' runs/star_search/r$N$s.out | tr '\n' ' ')"
done
TOP=$(python -c "
import json, os
r = [s for s in 'abcd' if os.path.exists(f'design/star/designs/r$N{s}_best.json')]
print(*sorted(r, key=lambda s: -json.load(open(f'design/star/designs/r$N{s}_best.json'))['catch'])[:2])")
log "best two searches: $TOP"

for x in $TOP start; do
  D=$([ $x = start ] && echo $START || echo design/star/designs/r$N${x}_best.json)
  R=star_spec$N$([ $x = start ] && echo _start || echo $x)_s
  mkdir -p runs/rl/$R
  $TRAIN --star_code $D --restore runs/rl/$SC/params_best.pkl --steps $SPEC_STEPS --evals 6 --name $R > runs/rl/$R/train.log 2>&1
  echo "EXIT $?" >> runs/rl/$R/train.log
  log "specialist $R on $D done: $(grep EVAL runs/rl/$R/train.log | tail -1)"
done

for x in $TOP start; do   # the same 2048 throws for all three, on the CPU in parallel
  D=$([ $x = start ] && echo $START || echo design/star/designs/r$N${x}_best.json)
  R=star_spec$N$([ $x = start ] && echo _start || echo $x)_s
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= nice -n 10 python -u scripts/eval/record_catches.py --run $R \
    --params runs/rl/$R/params_best.pkl --catcher star --design $D --tracker magnus --seed 2024 --n 2048 \
    --env obs=$OBS,aim=$AIM,star_print=$PRINT --tag r${N}_wide 2>&1 | grep caught >> $OUT &
done
wait
for x in $TOP; do
  python scripts/eval/compare_runs.py runs/catch_records/star_spec${N}_start_s_r${N}_wide.npz \
    runs/catch_records/star_spec$N${x}_s_r${N}_wide.npz >> $OUT
done
log "head-to-head (control on START first): $(grep -E 'caught|McNemar' $OUT | tr '\n' ' ')"
log "ALL DONE"
