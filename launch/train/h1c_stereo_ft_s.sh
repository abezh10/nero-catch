#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
# h1 = hood optimizer winner (hood_hoodB_2: design/legacy/hooded_catcher.py params, 152 g est., held-out static catch 0.56 vs
# rigid_1 0.52 / v2t 0.29 / v3 0.00; hoodB_3 scored 0.57 but its CAD loft is unreliable). Fine-tune the best webcam
# policy on it with REALISTIC ball contact. Printable part: design/legacy/stl/hood/hood_hoodB_2.step/.stl
# h1c = the same part with a 12x16 collision grid (244 tiles vs 554): same static catch, ~2x faster training.
# Starts from run C's final policy (v2t, realistic contact, 31.4%).
source "$ROOT/.venv/bin/activate"
cd $ROOT
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}
mkdir -p runs/rl/h1c_stereo_ft_s
python -u -m catch.train_mjx --catcher h1c --env cam --cams 2 --difficulty mixed --dpow 0.5 --arm fit --obs v2 --contact stiff \
  --restore runs/rl/v2t_stereo_v2c_s_r/params_best.pkl \
  --envs 4096 --steps 150_000_000 --evals 25 --eval_envs 2048 --name h1c_stereo_ft_s > runs/rl/h1c_stereo_ft_s/train.log 2>&1
echo "EXIT $?" >> runs/rl/h1c_stereo_ft_s/train.log
