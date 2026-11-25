"""Same throws/placements, two arm models: 'fast' = catcher parked at the catch pose (pure geometry),
'full' = arm starts at Q_READY and arrives at max joint speed (scripted test used by the optimizers)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from fasteval import ROOT, aim_errors, evaluate, make_throws
from objective import load
throws, errs = make_throws(60, seed=99), aim_errors(60, seed=321)
for scene, tilt, aim in (("models/scene_h1.xml", 15, -20), ("models/scene_r1.xml", 15, -20), ("models/scene_v2t.xml", -15, 20)):
    model = load(ROOT / scene, "stiff")
    for mode in ("fast", "full"):
        res = evaluate(model, [(tilt, aim, e) for e in (0.0, 1.5, 3.0)], throws, errs, mode)
        print(f"{scene:22s} {mode:4s}: " + " | ".join(f"err {k[2]}: {v[0]}/{v[1]} reachable" for k, v in res.items()), flush=True)
