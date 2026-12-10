import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from pathlib import Path
from catch.cam_env import CatchCamMJX
from watch_policy import load_policy
from cam_sweep import evaluate
POL = load_policy(Path("runs/rl/v2t_gpu/params_000112066560.pkl"), 48, 7)
for cat in ["v2t", "v2w13", "v2w15"]:
    row = []
    for sig in [0.0, 0.01, 0.02, 0.04]:
        env = CatchCamMJX(cat, difficulty="0.0")
        def obs_true(data, info, env=env, sig=sig):
            info = dict(info)
            b = sig * jax.random.normal(jax.random.fold_in(info["c_rng"], 1), (3,))
            info["c_x"] = jp.concatenate([data.qpos[env.adr:env.adr+3] + b, data.qvel[env.vadr:env.vadr+3]]); info["c_tx"] = data.time
            return CatchCamMJX._obs(env, data, info)
        env._obs = obs_true
        c, r = evaluate(env, POL, 256)
        row.append(f"{sig*100:.0f} cm: {c*100:4.1f}%")
    print(f"{cat:6s} caught with ball-position error per axis  " + "   ".join(row), flush=True)
