import os; os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys; sys.path[:0] = [".", *__import__("glob").glob("scripts/*/")]
from pathlib import Path
from catch.cam_env import CatchCamMJX
from cam_sweep import evaluate
from watch_policy import load_policy
pol = load_policy(Path("runs/rl/v2t_stereo_v2b/params_best.pkl"), 70, 7)
env = CatchCamMJX("r1", difficulty="full", n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff")
print("r1 model: ngeom", env.mj_model.ngeom, "cup mass", env.m_cup0, "mass range", env.mass_range, flush=True)
for d in ["full", "0.0"]:
    e = env if d == "full" else CatchCamMJX("r1", difficulty=d, n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff")
    c, r = evaluate(e, pol, 256)
    print(f"v2t policy zero-shot on r1 (stiff), difficulty {d}: caught {c*100:5.1f}%  reached {r*100:5.1f}%  (256 throws)", flush=True)
