"""Export one hood finalist: python design_opt/hood_export_one.py hood_hoodB_3   (or a round-2 name, e.g. hoodL3_2)"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import hooded_catcher as hc
name = sys.argv[1]
tops = {**json.loads((ROOT / "design_opt/logs/hood_top.json").read_text()), **json.loads((ROOT / "design_opt/logs/round2_top.json").read_text())}
d = tops[name]
out = ROOT / "design_opt/stl/hood"; out.mkdir(parents=True, exist_ok=True); os.chdir(out)
print(json.dumps(hc.export(hc.Params(**d["p"]), name), default=str)[:600], flush=True)
