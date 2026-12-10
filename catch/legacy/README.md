# catch/legacy/

The first CPU training setup (2026-11-20), replaced by the GPU environments in `catch/` (`mjx_env.py`, `cam_env.py`)
and `catch/train_mjx.py`. Kept so the `v1_ppo` and `v2_ppo` runs can be reproduced.

| File | What |
|---|---|
| `env.py` | Gymnasium catching environment (CPU MuJoCo; the ball is seen with a fixed delay and noise, no camera model) |
| `train.py` | PPO with Stable-Baselines3 on parallel CPU envs: `python -m catch.legacy.train --catcher v1 --envs 6 --hours 8 --name v1_ppo` |

Used by `launch/train/train_v1.sh`, `train_v2.sh`, `scripts/checks/env_smoke.py` and `scripts/viz/rl_watch.py`.
