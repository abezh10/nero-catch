import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from pathlib import Path
from catch.cam_env import CatchCamMJX
from watch_policy import load_policy
from cam_sweep import evaluate
POL = load_policy(Path("runs/rl/v2t_gpu/params_000112066560.pkl"), 48, 7)
for sig in [0.0, 0.005, 0.01, 0.02, 0.04]:
    env = CatchCamMJX("v2t", difficulty="0.0")
    def obs_true(data, info, env=env, sig=sig):
        info = dict(info)
        bias = jax.random.normal(info["c_cam_key"] if False else jax.random.PRNGKey(0), (3,)) * 0  # placeholder
        b = info["c_hist"][0, :3] * 0 + sig * jax.random.normal(jax.random.fold_in(info["c_rng"], 1), (3,))
        bp, bv = data.qpos[env.adr:env.adr+3] + b, data.qvel[env.vadr:env.vadr+3]
        info["c_x"] = jp.concatenate([bp, bv]); info["c_tx"] = data.time
        return CatchCamMJX._obs(env, data, info)
    env._obs = obs_true
    c, r = evaluate(env, POL, 256)
    print(f"perfect ball info + fixed per-throw position offset sigma {sig*100:3.1f} cm/axis: caught {c*100:5.1f}%  reached {r*100:5.1f}%", flush=True)
