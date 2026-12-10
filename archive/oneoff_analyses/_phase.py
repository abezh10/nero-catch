import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from pathlib import Path
from catch.cam_env import CatchCamMJX
from watch_policy import load_policy
from cam_sweep import evaluate
POL = load_policy(Path("runs/rl/v2t_gpu/params_000112066560.pkl"), 48, 7)
def variant(truth_before_lock, truth_near_catcher):
    env = CatchCamMJX("v2t", difficulty="0.0", n_cams=2)
    def obs(data, info, env=env):
        info = dict(info)
        bp, bv = data.qpos[env.adr:env.adr+3], data.qvel[env.vadr:env.vadr+3]
        c = env._cup(data)[0]
        use_truth = jp.array(False)
        if truth_before_lock: use_truth = use_truth | ~info["c_init"]
        if truth_near_catcher: use_truth = use_truth | (jp.linalg.norm(bp - c) < 0.15)
        info["c_x"] = jp.where(use_truth, jp.concatenate([bp, bv]), info["c_x"])
        info["c_tx"] = jp.where(use_truth, data.time, info["c_tx"])
        return CatchCamMJX._obs(env, data, info)
    env._obs = obs
    c, r = evaluate(env, POL, 256)
    print(f"2 webcams ideal; true ball before tracker lock={truth_before_lock!s:5}, true ball within 15 cm of catcher={truth_near_catcher!s:5}: caught {c*100:5.1f}%  reached {r*100:5.1f}%", flush=True)
for a, b in [(False, False), (True, False), (False, True), (True, True)]:
    variant(a, b)
