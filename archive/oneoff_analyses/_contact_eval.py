import os; os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys; sys.path[:0] = [".", *__import__("glob").glob("scripts/*/")]
from pathlib import Path
from catch.cam_env import CatchCamMJX
from cam_sweep import evaluate
from watch_policy import load_policy
for run, ck, cat in [("v2t_stereo_v2b", "params_best.pkl", "v2t"), ("v3_stereo_ft", "params_best_snapshot_contactcheck.pkl", "v3")]:
    pol = load_policy(Path(f"runs/rl/{run}/{ck}"), 70, 7)
    for contact in ("soft", "stiff"):
        c, r = evaluate(CatchCamMJX(cat, difficulty="full", n_cams=2, incup_latch=True, arm="fit", obs="v2", contact=contact), pol, 256)
        print(f"{run:16s} on {cat}, contact {contact:5s}: caught {c*100:5.1f}%  reached {r*100:5.1f}%  (256 throws, full realism)", flush=True)
