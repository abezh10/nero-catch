#!/bin/bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"; cd $ROOT
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
python design/legacy/optimize.py --run smoke --workers 3 --gens 1 --lam 3 --n 4 2>&1 | tail -3
python - <<'PY'
import sys; sys.path.insert(0, "design/legacy"); import gen
m = gen.write_stl(gen.V3_LIKE, "design/legacy/gen/v3like.stl"); print("stl", m.is_watertight, len(m.faces), round(m.volume*1e6,1), gen.volume_cm3(gen.V3_LIKE))
sc, info = gen.write_mjcf(gen.V3_LIKE, "v3like_vis", stl_path="design/legacy/gen/v3like.stl"); print(info)
import mujoco; mujoco.MjModel.from_xml_path(str(sc)); print("loads with visual ok")
PY
