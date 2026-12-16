#!/bin/bash
# One co-design round N on the plain star cup: shape-conditioned policy on designs near START -> cup search with that
# policy in the loop -> specialist on the winner -> head-to-head with the starting policy on the starting cup.
#   bash launch/pipelines/chain_round.sh 6                    # start from the current best: r3 cup, star_spec3_s, spread 0.05
#   bash launch/pipelines/chain_round.sh 6 design/star/designs/r3_best.json star_spec3_s 0.08
#   OBS=v3 AIM=exact TRAIN_EXTRA="--caps 1.0,0.5" bash launch/pipelines/chain_round.sh 6 \
#     design/star/designs/r3_loft.json runs/rl/star_caps_strong_s/params_000013107200.pkl 0.05 loft
# START_POLICY is a run (its params_best.pkl) or a checkpoint; FAMILY is radial or loft. From the environment: OBS (v2),
# AIM (shortcut) and TRAIN_EXTRA (more training flags, e.g. the calm policy's CAPS weights). SC_PARAMS=<checkpoint>
# skips the shape-conditioned training and searches with that checkpoint (to resume a round stopped in that stage).
# Writes runs/rl/star_sc<N>_s/, runs/star_search/r<N>*, design/star/designs/r<N>_best.json, runs/rl/star_spec<N>_s/ and
# runs/eval/r<N>_vs_r3.out (START_POLICY on START vs the specialist on the winner, same 2048 throws), and refuses to
# start if any of them exists. Log: runs/pipelines/chain_r<N>.log.
# Settings follow round 3 (launch/train/star_sc3_s.sh, star_spec3_s.sh, chain_r3.sh), which took ~3 h on an RTX 2080 Super,
# plus two CPU evaluations of 2048 throws.
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"; source "$ROOT/.venv/bin/activate"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
N=${1:?usage: chain_round.sh N [START_DESIGN] [START_POLICY] [SPREAD] [FAMILY]}
START=${2:-design/star/designs/r3_best.json}; POLICY=${3:-star_spec3_s}; SPREAD=${4:-0.05}; FAMILY=${5:-radial}
OBS=${OBS:-v2}; AIM=${AIM:-shortcut}
case $POLICY in
  *.pkl) PARAMS=$POLICY; BASE=$(basename "$(dirname "$POLICY")") ;;
  *) PARAMS=runs/rl/$POLICY/params_best.pkl; BASE=$POLICY ;;
esac
SC=star_sc${N}_s; SPEC=star_spec${N}_s; WIN=design/star/designs/r${N}_best.json; H2H=runs/eval/r${N}_vs_r3.out
for p in $([ -z "$SC_PARAMS" ] && echo runs/rl/$SC) runs/rl/$SPEC runs/star_search/r$N.out $WIN $H2H; do
  [ -e "$p" ] && { echo "$p already exists: pick another round number"; exit 1; }
done
[ -f "$START" ] && [ -f "$PARAMS" ] || { echo "missing $START or $PARAMS"; exit 1; }
log() { echo "[chain r$N $(date +%H:%M)] $*" >> runs/pipelines/chain_r$N.log; }
TRAIN="python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs $OBS
  --contact stiff --fps 60 --spin_model magnus --tracker magnus --cushion 0.5 --lr 1e-4 --envs 4096 --eval_envs 2048
  --aim $AIM --star_family $FAMILY $TRAIN_EXTRA"

log "start${SC_PARAMS:+ (resumed with $SC_PARAMS)}: $FAMILY designs near $START (spread $SPREAD), policy $PARAMS, obs $OBS, aim $AIM, extra '$TRAIN_EXTRA'"
if [ -z "$SC_PARAMS" ]; then
  mkdir -p runs/rl/$SC
  $TRAIN --star_spread $SPREAD --star_center $START --restore $PARAMS \
    --steps 40_000_000 --evals 8 --name $SC > runs/rl/$SC/train.log 2>&1
  echo "EXIT $?" >> runs/rl/$SC/train.log
  log "shape-conditioned policy done: $(grep EVAL runs/rl/$SC/train.log | tail -1)"
  SC_PARAMS=runs/rl/$SC/params_best.pkl
fi

python -u scripts/design/star_search.py --run $SC --params $SC_PARAMS --tag r$N --gens 25 --lam 16 --n 192 --sigma 0.04 \
  --start $START --family $FAMILY --obs $OBS --aim $AIM 2>&1 | grep --line-buffered -v W112 > runs/star_search/r$N.out
log "search done: $(grep HOLDOUT runs/star_search/r$N.out | tr '\n' ' ')"
[ -f runs/star_search/r${N}_best.json ] || { log "no r${N}_best.json, stopping"; exit 1; }
cp runs/star_search/r${N}_best.json design/star/designs/   # launchers and evaluations read round winners from there

mkdir -p runs/rl/$SPEC
$TRAIN --star_code $WIN --restore $SC_PARAMS \
  --steps 60_000_000 --evals 12 --name $SPEC > runs/rl/$SPEC/train.log 2>&1
echo "EXIT $?" >> runs/rl/$SPEC/train.log
log "specialist done: $(grep EVAL runs/rl/$SPEC/train.log | tail -1)"

for c in "$BASE $PARAMS $START" "$SPEC runs/rl/$SPEC/params_best.pkl $WIN"; do   # the same 2048 throws for both
  set -- $c
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python -u scripts/eval/record_catches.py --run $1 --params $2 --catcher star \
    --design $3 --tracker magnus --seed 2024 --n 2048 --env obs=$OBS,aim=$AIM --tag r${N}_h2h 2>&1 | grep caught >> $H2H
done
python scripts/eval/compare_runs.py runs/catch_records/${BASE}_r${N}_h2h.npz runs/catch_records/${SPEC}_r${N}_h2h.npz >> $H2H
log "head-to-head (start first): $(grep caught $H2H | tr '\n' ' ')"
log "ALL DONE"
