import os; os.environ["JAX_PLATFORMS"] = "cpu"
import sys; sys.path[:0] = [".", *__import__("glob").glob("scripts/*/")]
from pathlib import Path
from catch.cam_env import CatchCamMJX
from cam_sweep import evaluate
from watch_policy import load_policy, newest_params
path, label = newest_params(Path("runs/rl/v2t_stereo_scratch"), "best")
pol = load_policy(path, 48, 7); print("policy", label, flush=True)
for arm in ["legacy", "fit"]:
    for d in ["0.0", "1.0"]:
        c, r = evaluate(CatchCamMJX("v2t", difficulty=d, n_cams=2, incup_latch=True, arm=arm), pol, 512)
        print(f"arm model {arm:6s} difficulty {d}: caught {c*100:5.1f}%  reached {r*100:5.1f}%", flush=True)
