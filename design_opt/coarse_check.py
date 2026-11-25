"""Does a coarser collision grid (faster MJX training) catch like the 18x24 one? Same held-out throws, best setting."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import hood_gen as hg
from hood_gen import hc
from fasteval import ROOT, aim_errors, evaluate, make_throws
from objective import load
key = sys.argv[1] if len(sys.argv) > 1 else "hood_hoodB_2"
tops = {**json.load(open(HERE / "logs/hood_top.json")), **json.load(open(HERE / "logs/round2_top.json"))}
p = hc.Params(**tops[key]["p"])
throws, errs = make_throws(60, seed=99), aim_errors(60, seed=321)
for st, pts in ((18, 24), (14, 18), (12, 16), (10, 14)):
    sc, info = hg.write_scene(p, f"coarse_{st}x{pts}", stations=st, points=pts)
    res = evaluate(load(sc, "stiff"), [(15, -20, e) for e in (0.0, 1.5, 3.0)] + [(0, 0, 1.5), (30, 0, 1.5)], throws, errs, "full")
    print(f"{st}x{pts}: {info['n_geoms']} geoms, {info['mass_total_g']} g, rest {info['rest_mm']} | "
          + " | ".join(f"{k[0]}/{k[1]}/{k[2]}: {v[0]}" for k, v in res.items()), flush=True)
