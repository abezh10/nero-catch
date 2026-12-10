import sys, numpy as np, mujoco
sys.path.insert(0, "design/legacy")
from fasteval import *
model = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene_v3.xml")); data = mujoco.MjData(model)
cup_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("cup_col")}
throws, errs = make_throws(20), aim_errors(20)
sr0 = model.geom_solref.copy(); pr0 = model.geom_priority.copy()
for k, th in enumerate(throws):
    p, R = catcher_pose(th, 20, 0.0)
    q, ep, er = ik6_restarts(model, data, p, R, np.random.default_rng(k))
    if ep > 0.005: continue
    row = []
    for lab in ("base", "liner", "stiff"):
        model.geom_solref[:] = sr0; model.geom_priority[:] = pr0
        if lab == "liner": apply_contact(model, None, (-20000, -101))
        if lab == "stiff": apply_contact(model, (-150000, -71))
        ok, _ = full_trial(model, data, th, q, cup_geoms)
        adr = model.joint("ball").qposadr[0]; sid = model.site("cup_center").id
        rel = data.site_xmat[sid].reshape(3, 3).T @ (data.qpos[adr:adr+3] - data.site_xpos[sid])
        row.append(f"{lab}:{int(ok)} rel={np.round(rel*1000).astype(int)}")
    print(k, " | ".join(row))
