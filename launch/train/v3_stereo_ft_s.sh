#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# REALISTIC BALL CONTACT (--contact stiff): the soft default let the ball pass through the roof (v3 policy: 12% soft -> 0% stiff).
# New catcher (v3, 2026-11-23): fine-tune the best webcam policy (v2t_stereo_v2b, 25.0% at full realism)
# on the v3 model. Same observation layout (v2, 70 dims), measured arm, stereo, mixed difficulty skewed realistic. Catcher mass 128-140 g (printed part 120 g + bolts).
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/v3_stereo_ft_s
python -u -m catch.train_mjx --catcher v3 --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --restore runs/rl/v2t_stereo_v2b/params_best.pkl \
  --envs 4096 --steps 300_000_000 --evals 46 --eval_envs 2048 --name v3_stereo_ft_s > runs/rl/v3_stereo_ft_s/train.log 2>&1
echo "EXIT $?" >> runs/rl/v3_stereo_ft_s/train.log
