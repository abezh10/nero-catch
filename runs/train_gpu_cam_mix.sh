#!/bin/bash
# Fine-tune the hooded catcher (best base policy) on the webcam env with heavy randomization.
source ~/venvs/catch/bin/activate
cd /mnt/c/Users/abzhong/nero-catch
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
mkdir -p runs/rl/v2t_cam_mix
python -u -m catch.train_mjx --catcher v2t --env cam --restore runs/rl/v2t_cam/params_000032768000.pkl --difficulty mixed \
  --envs 4096 --steps 200_000_000 --evals 34 --eval_envs 2048 --name v2t_cam_mix > runs/rl/v2t_cam_mix/train.log 2>&1
echo "EXIT $?" >> runs/rl/v2t_cam_mix/train.log
