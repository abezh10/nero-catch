#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
python - <<'PY'
import sys, json; sys.path.insert(0, "design/legacy"); import gen
C = json.load(open("design/legacy/candidates.json"))
for k in ["rigid_1","rigid_3","compact_1","liner30_1","liner30_2","v3like"]:
    p = C[k]; fn = f"design/legacy/stl/catcher_{k}.stl"
    m, parts = gen.write_stl(p, fn)
    sc, info = gen.write_mjcf(p, k, stl_path=fn)
    rp = gen.repair(p)
    print(f"{k}: {fn}  parts watertight {all(q.is_watertight for q in parts)}  bbox(mm) {(m.bounds*1000).round(0).tolist()}  {info}")
    print("   params:", {a: round(b,1) if isinstance(b,float) else b for a,b in rp.items()})
PY
python design/legacy/plot_designs.py design/legacy/figures/candidates.png v3=v3like rigid_1=rigid_1 compact_1=compact_1 liner30_1=liner30_1
