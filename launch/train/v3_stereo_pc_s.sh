#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# REALISTIC BALL CONTACT (--contact stiff).
# (D) Privileged (asymmetric) critic: the value network also sees the true ball state, true prediction, tracker error and
# this throw's randomization; the policy sees exactly what it did before (70-dim v2 obs). Starts from the best v3
# fine-tune (B) with a fresh critic. Compare its eval curve against B's last 150M steps.
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/v3_stereo_pc_s
python -u -m catch.train_mjx --catcher v3 --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --priv --contact stiff \
  --restore runs/rl/v3_stereo_ft_s/params_best.pkl \
  --envs 4096 --steps 150_000_000 --evals 25 --eval_envs 2048 --name v3_stereo_pc_s > runs/rl/v3_stereo_pc_s/train.log 2>&1
echo "EXIT $?" >> runs/rl/v3_stereo_pc_s/train.log
