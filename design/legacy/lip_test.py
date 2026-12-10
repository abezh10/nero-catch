"""Quick check of the retaining lip on hoodB_2: same held-out throws, tilt 15 / aim -20, outcome breakdown."""
import json, sys
from dataclasses import replace
from pathlib import Path
import mujoco, numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import hood_gen as hg
from hood_gen import hc
from fasteval import aim_errors, make_throws, catcher_pose, ik6_restarts, full_trial
from objective import load
base = hc.Params(**json.load(open(HERE / "logs/hood_top.json"))["hood_hoodB_2"]["p"])
_, info0 = hg.write_scene(base, "liptest_0")
H = base.total_height; z_lip = info0["rest_mm"] + 33.5 + 4 + base.wall
print(f"H {H:.0f} mm, sill {base.z_sill:.0f} mm, rest {info0['rest_mm']:.1f} mm -> lip top at {z_lip:.0f} mm", flush=True)
throws, errs = make_throws(60, seed=99), aim_errors(60, seed=321)
for depth in (0.0, 8.0, 14.0):
    p = replace(base, lip_depth=depth, lip_at=z_lip / H)
    try:
        p.check()
    except ValueError as e:
        print(f"lip {depth} mm: invalid ({e})"); continue
    scene, info = hg.write_scene(p, f"liptest_{int(depth)}")
    model = load(scene, "stiff"); data = mujoco.MjData(model)
    cup = {i for i in range(model.ngeom) if model.geom(i).name.startswith("cup_col")}
    line = []
    for err in (0.0, 1.5, 3.0):
        cnt = dict(caught=0, out=0, unreach=0)
        for k, th in enumerate(throws):
            pp, R = catcher_pose(th, 15, -0.020); pp = pp + errs[k] * err / 100
            q, ep, er = ik6_restarts(model, data, pp, R, np.random.default_rng(1000 + k))
            if ep > 0.005 or er > 5:
                cnt["unreach"] += 1; continue
            ok, touched = full_trial(model, data, th, q, cup)
            cnt["caught" if ok else "out"] += 1
        line.append(f"err {err}: caught {cnt['caught']} out {cnt['out']} unreach {cnt['unreach']}")
    print(f"lip {depth:4.1f} mm (hole r {hc.lip_hole_radius(p) if depth else float('nan'):.1f}, {info['mass_total_g']} g, rest {info['rest_mm']}): " + " | ".join(line), flush=True)
