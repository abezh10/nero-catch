"""Export the hood optimizer finalists (design/legacy/logs/hood_top.json) to STEP/STL/JSON in design/legacy/stl/hood/."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "design" / "legacy"))
import hooded_catcher as hc
out = ROOT / "design" / "legacy" / "stl" / "hood"; out.mkdir(parents=True, exist_ok=True); os.chdir(out)
for name, d in json.loads((ROOT / "design/legacy/logs/hood_top.json").read_text()).items():
    hc.export(hc.Params(**d["p"]), name); print("exported", name, flush=True)
