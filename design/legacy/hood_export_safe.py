"""Step-by-step export of one hood design with timing, for shapes where hooded_catcher.export runs out of memory.
    python design/legacy/hood_export_safe.py hood_hoodB_3 [stl_tolerance_mm]
"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "design" / "legacy"))
import cadquery as cq
import hooded_catcher as hc
# hc.CLEAN_CUTS = False   # only if OCC face merging still runs out of memory
name = sys.argv[1]; tol = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
d = json.loads((ROOT / "design/legacy/logs/hood_top.json").read_text())[name]
out = ROOT / "design/legacy/stl/hood"; out.mkdir(parents=True, exist_ok=True); os.chdir(out)
t = time.time(); shape = hc.build(hc.Params(**d["p"])); print(f"build {time.time()-t:.0f}s", flush=True)
t = time.time(); cq.exporters.export(shape, f"{name}.step"); print(f"step {time.time()-t:.0f}s", flush=True)
t = time.time(); cq.exporters.export(shape, f"{name}.stl", tolerance=tol, angularTolerance=0.3); print(f"stl (tol {tol} mm) {time.time()-t:.0f}s", flush=True)
(out / f"{name}.json").write_text(json.dumps({"params": d["p"], "metrics": hc.catch_metrics(hc.Params(**d["p"]))}, indent=1, default=str))
print("ok", flush=True)
