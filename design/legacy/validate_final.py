"""Held-out validation of candidate designs on the SAME throws/aim errors for every design.

    python design/legacy/validate_final.py <label> <scene.xml | candidate key> [--contact stiff] [--liner 0.3]
Throws: seed 99 (optimiser used seed 7), n=60.  Grid: tilt {-15,0,15,30,45} x aim {-20,0,20} mm x err {0,1.5,3} cm.
Writes design/legacy/logs/val_<label>_<contact>_<liner>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen  # noqa: E402
from fasteval import ROOT, aim_errors, evaluate, make_throws  # noqa: E402
from objective import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("label"); ap.add_argument("design")
ap.add_argument("--contact", default="stiff"); ap.add_argument("--liner", type=float, default=None)
ap.add_argument("--liner_prefix", default="cup_col")
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--tilts", type=float, nargs="*", default=[-15, 0, 15, 30, 45])
ap.add_argument("--aims", type=float, nargs="*", default=[-20, 0, 20])
ap.add_argument("--errs", type=float, nargs="*", default=[0, 1.5, 3])
a = ap.parse_args()

if a.design.endswith(".xml"):
    scene = ROOT / a.design
else:
    cands = json.loads((HERE / "candidates.json").read_text())
    scene, info = gen.write_mjcf(cands[a.design], f"val_{a.label}")
t = time.time()
model = load(scene, a.contact, a.liner, a.liner_prefix)
throws, errs = make_throws(a.n, seed=99), aim_errors(a.n, seed=321)
settings = [(ti, am, e) for ti in a.tilts for am in a.aims for e in a.errs]
res = evaluate(model, settings, throws, errs, "full")
out = {f"{k[0]:g}/{k[1]:g}/{k[2]:g}": list(v) for k, v in res.items()}
fn = HERE / "logs" / f"val_{a.label}_{a.contact}_{a.liner}.json"
fn.write_text(json.dumps(out))
for e in a.errs:
    fr = {k: v[0] / v[2] for k, v in res.items() if k[2] == e}
    best = max(fr, key=fr.get)
    top3 = np.mean(sorted(fr.values(), reverse=True)[:3])
    print(f"{a.label:12s} {a.contact} liner={a.liner} err {e:3.1f} cm: best {fr[best]:.2f} at tilt {best[0]:g} aim {best[1]:g}; top-3 mean {top3:.2f}; grid mean {np.mean(list(fr.values())):.2f}")
print(f"[{time.time()-t:.0f}s]")
