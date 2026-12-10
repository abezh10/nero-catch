import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from pathlib import Path
from catch.cam_env import CatchCamMJX
from watch_policy import load_policy
from cam_sweep import evaluate
POL = load_policy(Path("runs/rl/v2t_gpu/params_000112066560.pkl"), 48, 7)
for blind in [False, True]:
    env = CatchCamMJX("v2t", difficulty="0.0", incup_latch=blind)
    def obs_true(data, info, env=env, blind=blind):
        info = dict(info)
        bp, bv = data.qpos[env.adr:env.adr+3], data.qvel[env.vadr:env.vadr+3]
        info["c_x"] = jp.concatenate([bp, bv]); info["c_tx"] = data.time
        if blind:   # latch on the TRUE ball: once within 6 cm of the catcher, report the catcher instead
            c = env._cup(data)[0]
            near = jp.linalg.norm(bp - c) < 0.06
            info["c_incup"] = info["c_incup"] | near
        return CatchCamMJX._obs(env, data, info)
    env._obs = obs_true
    c, r = evaluate(env, POL, 256)
    print(f"perfect ball info, blind inside catcher={blind!s:5}: caught {c*100:5.1f}%  reached {r*100:5.1f}%", flush=True)
