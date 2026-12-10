#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
python - <<'PY'
import sys; sys.path.insert(0, "design/legacy"); import gen
m, parts = gen.write_stl(gen.V3_LIKE, "design/legacy/gen/v3like.stl"); print("stl parts watertight", [q.is_watertight for q in parts], [round(q.volume*1e6,1) for q in parts], gen.volume_cm3(gen.V3_LIKE))
sc, info = gen.write_mjcf(gen.V3_LIKE, "v3like_vis", stl_path="design/legacy/gen/v3like.stl"); print(info)
import mujoco; mujoco.MjModel.from_xml_path(str(sc)); print("loads with visual ok")
PY
