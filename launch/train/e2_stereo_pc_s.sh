#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# e2 + privileged critic: same webcam policy and catcher (rigidE2_2), but during training the value network also sees the
# true ball state and this throw's randomization (asymmetric actor-critic; the policy still only gets camera observations,
# so it runs unchanged on the real arm). Continues from the e2 fine-tune's best checkpoint with a fresh critic.
# (Only tried before on v3, which could not catch at all, so it has not yet been tested on a working catcher.)
source "$ROOT/.venv/bin/activate"
cd $ROOT
RUN=${RUN:-e2_stereo_pc_s}   # RUN=<new name> bash launch/train/e2_stereo_pc_s.sh trains into runs/rl/<new name>/ instead
[ -e runs/rl/$RUN/params_best.pkl ] && [ -z "$OVERWRITE" ] && { echo "runs/rl/$RUN exists: set RUN=<new name> (or OVERWRITE=1)"; exit 1; }
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/$RUN
python -u -m catch.train_mjx --catcher e2 --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --priv --contact stiff \
  --restore runs/rl/e2_stereo_ft_s/params_best.pkl \
  --envs 4096 --steps 150_000_000 --evals 25 --eval_envs 2048 --name $RUN > runs/rl/$RUN/train.log 2>&1
echo "EXIT $?" >> runs/rl/$RUN/train.log
