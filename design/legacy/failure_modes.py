"""Why does a design lose reachable throws? Classify each throw at a setting: caught / touched-then-lost (bounce-out) /
never touched (missed, aim error). Same held-out throws as validate_final.py (seed 99, aim errors seed 321).
    python design/legacy/failure_modes.py models/scene_h1.xml --tilt 15 --aim -20
"""
import argparse, sys
from pathlib import Path
import mujoco, numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from fasteval import ROOT, aim_errors, make_throws, catcher_pose, ik6_restarts, full_trial  # noqa
from objective import load  # noqa
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--tilt", type=float, default=15)
ap.add_argument("--aim", type=float, default=-20); ap.add_argument("--n", type=int, default=60)
a = ap.parse_args()
model = load(ROOT / a.scene, "stiff"); data = mujoco.MjData(model)
cup = {i for i in range(model.ngeom) if model.geom(i).name.startswith("cup_col")}
throws, errs = make_throws(a.n, seed=99), aim_errors(a.n, seed=321)
for err in (0.0, 1.5, 3.0):
    cnt = dict(caught=0, bounced_out=0, missed=0, unreachable=0)
    for k, th in enumerate(throws):
        p, R = catcher_pose(th, a.tilt, a.aim / 1000); p = p + errs[k] * err / 100
        q, ep, er = ik6_restarts(model, data, p, R, np.random.default_rng(1000 + k))
        if ep > 0.005 or er > 5:
            cnt["unreachable"] += 1; continue
        ok, touched = full_trial(model, data, th, q, cup)
        cnt["caught" if ok else ("bounced_out" if touched else "missed")] += 1
    print(f"{a.scene} tilt {a.tilt:g} aim {a.aim:g} err {err:.1f} cm: {cnt}", flush=True)
