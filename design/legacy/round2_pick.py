"""Top designs of the round-2 runs -> MuJoCo scenes for held-out validation, params in logs/round2_top.json.
    python design/legacy/round2_pick.py rigidE2 hoodL3 [--k 3]
rigid runs (logs/opt_<run>.jsonl, design/legacy/gen.py) and hood runs (logs/hood_<run>.jsonl, design/legacy/hooded_catcher.py).
"""
import argparse, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import gen, hood_gen as hg
from hood_gen import hc
ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--k", type=int, default=3)
a = ap.parse_args()
out_f = HERE / "logs" / "round2_top.json"
top = json.loads(out_f.read_text()) if out_f.exists() else {}
for run in a.runs:
    hood = (HERE / "logs" / f"hood_{run}.jsonl").exists()
    log = HERE / "logs" / (f"hood_{run}.jsonl" if hood else f"opt_{run}.jsonl")
    rows = sorted((r for r in map(json.loads, log.read_text().splitlines()) if "err" not in r and "p" in r), key=lambda r: -r["f"])
    picked, keys = [], set()
    for r in rows:
        key = tuple(round(x, 3) for x in r["u"])
        if key not in keys:
            keys.add(key); picked.append(r)
        if len(picked) == a.k:
            break
    for i, r in enumerate(picked, 1):
        name = f"{run}_{i}"
        if hood:
            scene, info = hg.write_scene(hc.Params(**r["p"]), name)
        else:
            scene, info = gen.write_mjcf(r["p"], name)
        top[name] = dict(kind="hood" if hood else "rigid", p=r["p"], f=r["f"], s=r["s"], scene=str(Path(scene).relative_to(HERE.parents[1])))
        print(name, f"f {r['f']:.3f}", scene, flush=True)
out_f.write_text(json.dumps(top, indent=1))
