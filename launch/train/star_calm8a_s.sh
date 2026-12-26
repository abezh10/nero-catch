#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Step 1 of the calm pipeline on the round-8 cup (r8a, thin wall): its specialist star_spec8a_s (CAPS 1.0/0.5 already)
# plus the hold-still cost after the catch, ramped in over 6M steps, as star_caps_still_s did on r3. Cup mass as
# printed with the thin wall (--star_print thin). Next: star_live8a_s.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_calm8a_s}   # RUN=<new name> bash launch/train/star_calm8a_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v3 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r8a_best.json --star_print thin --cushion 0.5 \
  --lr 1e-4 --aim exact --caps 1.0,0.5 --still 20 --effort_ramp 6_000_000 --restore runs/rl/star_spec8a_s/params_best.pkl \
  --envs 4096 --steps 24_000_000 --evals 8 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
