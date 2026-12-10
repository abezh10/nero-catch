import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
from pathlib import Path
from catch.cam_env import CatchCamMJX
from watch_policy import load_policy
from cam_sweep import evaluate
POL = load_policy(Path("runs/rl/v2t_gpu/params_000112066560.pkl"), 48, 7)
for lag, latch in [(0.0, False), (0.0, True), (0.04, True)]:
    for d in ["0.0", "0.5", "1.0"]:
        c, r = evaluate(CatchCamMJX("v2t", difficulty=d, obs_lag=lag, incup_latch=latch), POL, 256)
        print(f"lag {lag*1000:2.0f} ms  in-catcher latch {latch!s:5}  difficulty {d}: caught {c*100:5.1f}%  reached {r*100:5.1f}%", flush=True)
