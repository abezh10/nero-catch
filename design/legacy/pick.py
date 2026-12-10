"""Collect the top designs from the optimiser logs into design/legacy/candidates.json (keeps existing keys)."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); import gen
K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
fn = HERE / "candidates.json"
C = json.loads(fn.read_text()) if fn.exists() else {}
C.update({"v3like": gen.V3_LIKE, "v2like": gen.V2_LIKE})
for run in [r for r in ["rigid", "liner30", "compact"] if (HERE / f"logs/opt_{r}.jsonl").exists()]:
    L = sorted((json.loads(l) for l in open(HERE / f"logs/opt_{run}.jsonl")), key=lambda o: -o["f"])
    picked = []
    for o in L:
        u = np.array(o["u"])
        if all(np.linalg.norm(u - np.array(q["u"])) > 0.15 for q in picked):
            picked.append(o)
        if len(picked) == K: break
    for i, o in enumerate(picked):
        C[f"{run}_{i+1}"] = o["p"]
        print(f"{run}_{i+1}: f={o['f']:.3f} s={o['s']:.3f} gen {o['gen']} mass {o['mass_g']:.0f} g", {k: round(v, 1) for k, v in o["p"].items() if k != "cap"})
fn.write_text(json.dumps(C, indent=1))
