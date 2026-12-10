import sys, numpy as np, mujoco
sys.path.insert(0, "design/legacy")
from fasteval import *
from catch.throws import drag_accel
from throw_preview import PERCEPTION_DELAY
model = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene_v3.xml")); data = mujoco.MjData(model)
throws = make_throws(20); sr0 = model.geom_solref.copy(); pr0 = model.geom_priority.copy()
th = throws[int(sys.argv[1])]
p, R = catcher_pose(th, 20, 0.0); q, ep, er = ik6_restarts(model, data, p, R, np.random.default_rng(int(sys.argv[1])))
for lab in ("base", "liner"):
    model.geom_solref[:] = sr0; model.geom_priority[:] = pr0
    if lab == "liner": apply_contact(model, None, (-20000, -101))
    adr, vadr, bid = model.joint("ball").qposadr[0], model.joint("ball").dofadr[0], model.body("ball").id
    vmax = model.numeric("joint_max_vel").data; dt = model.opt.timestep
    mujoco.mj_resetData(model, data); data.qpos[:7] = q; data.ctrl[:] = q
    model.geom_size[model.geom("ball").id][0] = th["radius"]
    data.qpos[adr:adr+3] = th["p0"]; data.qpos[adr+3:adr+7] = [1,0,0,0]; data.qvel[vadr:vadr+3] = th["v0"]
    sid = model.site("cup_center").id; print("==", lab, "v_arrive", np.round(th["v_arrive"],2))
    for i in range(int((th["T"] + 0.5) / dt)):
        v = data.qvel[vadr:vadr+3]; data.xfrc_applied[bid,:3] = th["mass"]*drag_accel(v, th["cd"], th["radius"], th["mass"])
        mujoco.mj_step(model, data)
        if data.time > th["T"] - 0.03 and data.time < th["T"] + 0.12 and i % 2 == 0:
            Rc = data.site_xmat[sid].reshape(3,3); rel = Rc.T @ (data.qpos[adr:adr+3]-data.site_xpos[sid]); vr = Rc.T @ data.qvel[vadr:vadr+3]
            dmin = min([data.contact[c].dist for c in range(data.ncon)] or [0])
            print(f"t-T={1000*(data.time-th['T']):6.0f}ms rel(mm)={np.round(rel*1000).astype(int)} v_cup={np.round(vr,2)} ncon={data.ncon} mindist={1000*dmin:6.1f}mm")
