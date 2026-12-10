#!/usr/bin/env bash
ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source "$ROOT/.venv/bin/activate"
cd $ROOT
python - <<'PY'
import mujoco, trimesh, imageio
print("mujoco", mujoco.__version__)
m = mujoco.MjModel.from_xml_path("models/scene.xml")
print(f"compiled: nbody={m.nbody} njnt={m.njnt} ngeom={m.ngeom} nu={m.nu} nmesh={m.nmesh}")
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
print("cup_center", d.site("cup_center").xpos.round(4), "cup axis z", d.site("cup_center").xmat.reshape(3,3)[:,2].round(3) if False else d.body("cup").xmat.reshape(3,3)[:,2].round(3))
print("total arm mass incl cup: %.3f kg" % sum(m.body_mass[m.body("base_link").id:m.body("cup").id+1]))
PY
