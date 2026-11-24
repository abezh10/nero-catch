"""Export the hood optimizer finalists (design_opt/logs/hood_top.json) to STEP/STL/JSON in design_opt/stl/hood/."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import hooded_catcher as hc
out = ROOT / "design_opt" / "stl" / "hood"; out.mkdir(parents=True, exist_ok=True); os.chdir(out)
for name, d in json.loads((ROOT / "design_opt/logs/hood_top.json").read_text()).items():
    hc.export(hc.Params(**d["p"]), name); print("exported", name, flush=True)
