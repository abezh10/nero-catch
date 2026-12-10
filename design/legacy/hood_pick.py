"""Pick the top designs from the hood optimizer logs and write their MuJoCo scenes for held-out validation.

    python design/legacy/hood_pick.py [--k 3]
Writes design/legacy/gen/scene_hood_<run>_<rank>.xml and design/legacy/logs/hood_top.json (params + training score).
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hood_gen as hg  # noqa: E402
from hood_gen import hc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=3)
a = ap.parse_args()

top = {}
for run in ("hoodA", "hoodB"):
    rows = [json.loads(l) for l in (HERE / "logs" / f"hood_{run}.jsonl").read_text().splitlines() if l.strip()]
    rows = sorted((r for r in rows if "err" not in r), key=lambda r: -r["f"])
    picked, keys = [], set()
    for r in rows:
        key = tuple(round(x, 3) for x in r["u"])
        if key in keys:
            continue
        keys.add(key); picked.append(r)
        if len(picked) == a.k:
            break
    for i, r in enumerate(picked, 1):
        name = f"hood_{run}_{i}"
        scene, info = hg.write_scene(hc.Params(**r["p"]), name)
        top[name] = dict(run=run, rank=i, gen=r["gen"], f_train=r["f"], s_train=r["s"], mass_g=r["mass_g"],
                         rest_mm=r["rest_mm"], scene=str(scene.relative_to(HERE.parents[1])).replace("\\", "/"), p=r["p"])
        print(f"{name}: train score {r['f']:.3f} (catch {r['s']:.3f}, {r['mass_g']:.0f} g, gen {r['gen']}) -> {top[name]['scene']}")
(HERE / "logs" / "hood_top.json").write_text(json.dumps(top, indent=1))
