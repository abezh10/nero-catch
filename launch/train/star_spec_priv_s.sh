#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# Specialist + asymmetric actor-critic: the critic also sees the true ball state and this throw's randomization;
# the policy still sees only the camera tracker (deployable). Teacher-student imitation lost catches (imitation gap),
# so this is the sensing step. Starts from the specialist (85.6%), fresh critic.
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-star_spec_priv_s}   # RUN=<new name> bash launch/train/star_spec_priv_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher star --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --fps 60 --spin_model magnus --tracker magnus --star_code design/star/designs/r2_best.json --cushion 0.5 --lr 1e-4 --priv \
  --restore runs/rl/star_spec_s/params_best.pkl \
  --envs 4096 --steps 60_000_000 --evals 12 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
