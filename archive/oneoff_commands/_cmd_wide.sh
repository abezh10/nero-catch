ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate
cd $ROOT
python - <<'PY'
import trimesh, numpy as np
m = trimesh.load("assets/catcher/catcher_v2.stl")
print("v2 bounds (mm):", np.round(m.bounds * (1000 if m.extents.max() < 1 else 1), 1).tolist())
for s, tag in [(1.3, "w130"), (1.5, "w150")]:
    mm = m.copy(); mm.apply_transform(np.diag([s, s, 1.0, 1.0])); mm.export(f"assets/catcher/catcher_v2_{tag}.stl")
    print(tag, "bounds:", np.round(mm.bounds * (1000 if mm.extents.max() < 1 else 1), 1).tolist())
PY
python tools/build_model.py v2w13 v2w15 2>&1 | tail -6
