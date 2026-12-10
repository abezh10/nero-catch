#!/bin/bash
# Round 5 "clean-up": smooth-design policy -> 3 searches with a bumpiness penalty and lower-noise scoring ->
# specialist -> head-to-head. Starts from whichever of r3 / r4 won round 4's head-to-head. Log: runs/pipelines/chain_r5.log
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
cd "$ROOT"; source "$ROOT/.venv/bin/activate"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
log() { echo "[chain $(date +%H:%M)] $*" >> runs/pipelines/chain_r5.log; }
until grep -q "ALL DONE\|stopping" runs/pipelines/chain_r4.log 2>/dev/null; do sleep 60; done
pick=$(python - <<'PY'
import re
try:
    v = [float(x) for x in re.findall(r"\[cam\s*\] catch\s+([\d.]+)%", open("runs/eval/r3_vs_r4.out").read())]
except FileNotFoundError:
    v = []
print("r4" if len(v) >= 2 and v[1] > v[0] + 1.0 else "r3")
PY
)
if [ "$pick" = r4 ]; then CAT=star_rib; SRC=design/star/designs/r4_best.json; SPEC=star_spec4_s; else CAT=star; SRC=design/star/designs/r3_best.json; SPEC=star_spec3_s; fi
log "start from $pick ($CAT, $SRC, policy $SPEC)"
JAX_PLATFORMS=cpu python -c "
import json, numpy as np; from catch import star_cup as SC
u = np.array(json.load(open('$SRC'))['u']); s = SC.smoothed(u)
json.dump(dict(u=s.tolist()), open('runs/star_search/r5_center.json', 'w'))
print('rough %.3f -> %.3f' % (float(SC.roughness(u)), float(SC.roughness(s))))" >> runs/pipelines/chain_r5.log 2>&1
mkdir -p runs/rl/star_sc5_s
python -u -m catch.train_mjx --catcher $CAT --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_spread 0.15 --star_smooth --star_center runs/star_search/r5_center.json --lr 1e-4 \
  --restore runs/rl/$SPEC/params_best.pkl \
  --envs 4096 --steps 40_000_000 --evals 8 --eval_envs 2048 --name star_sc5_s > runs/rl/star_sc5_s/train.log 2>&1
log "round 5 policy done: $(grep EVAL runs/rl/star_sc5_s/train.log | tail -1)"
for s in 0 1 2; do
  python -u scripts/design/star_search.py --catcher $CAT --run star_sc5_s --tag r5s$s --seed $s --gens 25 --lam 16 --n 384 --sigma 0.05 \
    --smooth 0.2 --rough0 0.03 --start runs/star_search/r5_center.json 2>&1 | grep --line-buffered -v W112 > runs/star_search/r5s$s.out
  log "search r5s$s: $(grep HOLDOUT runs/star_search/r5s$s.out | tr '\n' ' ')"
done
python - >> runs/pipelines/chain_r5.log 2>&1 <<'PY'
import json, shutil
best, bf = None, -9
for s in range(3):
    try:
        d = json.load(open(f"runs/star_search/r5s{s}_best.json"))
    except FileNotFoundError:
        continue
    f = d["catch"] - 0.05 * max(0, d["mass_g"] - 100) / 100 - 0.2 * max(0, d["rough"] - 0.03)
    print(f"r5s{s}: catch {d['catch']*100:.1f}% mass {d['mass_g']:.0f} g rough {d['rough']:.3f} score {f:.3f}")
    if f > bf:
        best, bf = s, f
shutil.copy(f"runs/star_search/r5s{best}_best.json", "runs/star_search/r5_best.json"); print("winner r5s%d" % best)
PY
[ -f runs/star_search/r5_best.json ] || { log "no r5_best.json, stopping"; exit 1; }
mkdir -p runs/rl/star_spec5_s
python -u -m catch.train_mjx --catcher $CAT --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code runs/star_search/r5_best.json --lr 1e-4 \
  --restore runs/rl/star_sc5_s/params_best.pkl \
  --envs 4096 --steps 40_000_000 --evals 8 --eval_envs 2048 --name star_spec5_s > runs/rl/star_spec5_s/train.log 2>&1
log "specialist r5 done: $(grep EVAL runs/rl/star_spec5_s/train.log | tail -1)"
: > runs/eval/r5_h2h.out
for c in "star star_spec3_s design/star/designs/r3_best.json" "$CAT star_spec5_s runs/star_search/r5_best.json"; do
  set -- $c
  echo "== $2 $3" >> runs/eval/r5_h2h.out
  python -u scripts/eval/ceiling_tests.py --catcher $1 --run $2 --design $3 --n 2048 --senses cam --no_reach 2>&1 | grep -v W112 >> runs/eval/r5_h2h.out
done
log "head-to-head: $(grep '\[cam' runs/eval/r5_h2h.out | tr '\n' ' ')"
JAX_PLATFORMS=cpu python design/star/star_build.py --export runs/star_search/r5_best.json r5_best >> runs/pipelines/chain_r5.log 2>&1
log "ALL DONE"
