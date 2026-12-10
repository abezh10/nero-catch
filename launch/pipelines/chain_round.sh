#!/bin/bash
# One co-design round N on the plain star cup: shape-conditioned policy on designs near START -> cup search with that
# policy in the loop -> specialist on the winner -> head-to-head with the current best (r3 cup + star_spec3_s).
#   bash launch/pipelines/chain_round.sh 6                    # start from the current best: r3 cup, star_spec3_s, spread 0.05
#   bash launch/pipelines/chain_round.sh 6 design/star/designs/r3_best.json star_spec3_s 0.08
# Writes runs/rl/star_sc<N>_s/, runs/star_search/r<N>*, design/star/designs/r<N>_best.json, runs/rl/star_spec<N>_s/ and
# runs/eval/r<N>_vs_r3.out, and refuses to start if any of them exists. Log: runs/pipelines/chain_r<N>.log.
# Settings follow round 3 (launch/train/star_sc3_s.sh, star_spec3_s.sh, chain_r3.sh), which took ~3 h on an RTX 2080 Super,
# plus two CPU evaluations of 2048 throws.
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"; source "$ROOT/.venv/bin/activate"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
N=${1:?usage: chain_round.sh N [START_DESIGN] [START_RUN] [SPREAD]}
START=${2:-design/star/designs/r3_best.json}; POLICY=${3:-star_spec3_s}; SPREAD=${4:-0.05}
SC=star_sc${N}_s; SPEC=star_spec${N}_s; WIN=design/star/designs/r${N}_best.json; H2H=runs/eval/r${N}_vs_r3.out
for p in runs/rl/$SC runs/rl/$SPEC runs/star_search/r$N.out $WIN $H2H; do
  [ -e "$p" ] && { echo "$p already exists: pick another round number"; exit 1; }
done
[ -f "$START" ] && [ -f runs/rl/$POLICY/params_best.pkl ] || { echo "missing $START or runs/rl/$POLICY/params_best.pkl"; exit 1; }
log() { echo "[chain r$N $(date +%H:%M)] $*" >> runs/pipelines/chain_r$N.log; }
TRAIN="python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2
  --contact stiff --fps 60 --spin_model magnus --tracker magnus --cushion 0.5 --lr 1e-4 --envs 4096 --eval_envs 2048"

log "start: designs near $START (spread $SPREAD), policy $POLICY"
mkdir -p runs/rl/$SC
$TRAIN --star_spread $SPREAD --star_center $START --restore runs/rl/$POLICY/params_best.pkl \
  --steps 40_000_000 --evals 8 --name $SC > runs/rl/$SC/train.log 2>&1
echo "EXIT $?" >> runs/rl/$SC/train.log
log "shape-conditioned policy done: $(grep EVAL runs/rl/$SC/train.log | tail -1)"

python -u scripts/design/star_search.py --run $SC --tag r$N --gens 25 --lam 16 --n 192 --sigma 0.04 \
  --start $START 2>&1 | grep --line-buffered -v W112 > runs/star_search/r$N.out
log "search done: $(grep HOLDOUT runs/star_search/r$N.out | tr '\n' ' ')"
[ -f runs/star_search/r${N}_best.json ] || { log "no r${N}_best.json, stopping"; exit 1; }
cp runs/star_search/r${N}_best.json design/star/designs/   # launchers and evaluations read round winners from there

mkdir -p runs/rl/$SPEC
$TRAIN --star_code $WIN --restore runs/rl/$SC/params_best.pkl \
  --steps 60_000_000 --evals 12 --name $SPEC > runs/rl/$SPEC/train.log 2>&1
echo "EXIT $?" >> runs/rl/$SPEC/train.log
log "specialist done: $(grep EVAL runs/rl/$SPEC/train.log | tail -1)"

for c in "star_spec3_s design/star/designs/r3_best.json" "$SPEC $WIN"; do   # the same 2048 throws for both
  set -- $c
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -u scripts/eval/ceiling_tests.py --catcher star --run $1 --design $2 \
    --n 2048 --senses cam --no_reach 2>&1 | grep -v W112 >> $H2H
done
log "head-to-head (r3 first): $(grep '\[cam' $H2H | tr '\n' ' ')"
log "ALL DONE"
