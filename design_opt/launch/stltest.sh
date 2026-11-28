ROOT="${NERO_ROOT:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}"   # project root (override with NERO_ROOT)
source ~/venvs/catch/bin/activate; cd $ROOT
python - <<'PY'
import sys; sys.path.insert(0,"design_opt"); import gen
m, parts = gen.write_stl(gen.V3_LIKE, "design_opt/gen/v3like.stl"); print("stl parts watertight", [q.is_watertight for q in parts], [round(q.volume*1e6,1) for q in parts], gen.volume_cm3(gen.V3_LIKE))
sc, info = gen.write_mjcf(gen.V3_LIKE, "v3like_vis", stl_path="design_opt/gen/v3like.stl"); print(info)
import mujoco; mujoco.MjModel.from_xml_path(str(sc)); print("loads with visual ok")
PY
