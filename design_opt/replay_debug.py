import sys, numpy as np, mujoco
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_eval as rv
ROOT = rv.ROOT
gs, site, ballp = rv.cup_geoms_from_scene(ROOT / "models/scene_e2.xml")
rec = rv.Records(rv.REC, ref_site=site)
model = rv.build_replay_model(gs, site, ballp)
data = mujoco.MjData(model)
print("ngeom", model.ngeom, "site", site, "ball", ballp)
idx = [i for i in rec.usable[:60] if rec.caught[i]][:8]
for i in idx:
    k0 = rec.k0[i]
    # replay and log ball position per control step
    rv_hist = []
    orig = rv.replay_one
    mujoco.mj_resetData(model, data)
    K = 60; n_sub = 5; cb = model.body("ball").id; s_id = model.site("cup_center").id
    model.geom_solref[model.geom("ball").id] = [rv.STIFF[0], rec.sr[i]]
    data.qpos[7:10] = rec.bp[i, k0]; data.qpos[10:14] = [1, 0, 0, 0]; data.qvel[6:9] = rec.bv[i, k0]
    devs, dcup, ncon = [], [], []
    for k in range(k0, k0 + K):
        p0, p1 = rec.cup_p[i, k], rec.cup_p[i, k + 1]; q0, q1 = rec.cup_q[i, k], rec.cup_q[i, k + 1]
        v_lin = (p1 - p0) / rec.dt; w = rv.ang_vel(q0, q1, rec.dt)
        for s in range(n_sub):
            t = s / n_sub
            data.qpos[0:3] = p0 + t * (p1 - p0); data.qpos[3:7] = rv.quat_slerp(q0, q1, t)
            Rb = rv.quat_to_mat(data.qpos[3:7]); data.qvel[0:3] = v_lin; data.qvel[3:6] = Rb.T @ w
            v = data.qvel[6:9]
            data.xfrc_applied[cb, :3] = rec.mass[i] * (-rec.cdrag[i] * np.linalg.norm(v) * v + np.cross(rec.spin[i], v))
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        devs.append(np.linalg.norm(data.qpos[7:10] - rec.bp[i, k + 1]))
        dcup.append(np.linalg.norm(rec.bp[i, k + 1] - rec.centre(i, k + 1, site)))
        ncon.append(data.ncon)
    devs = np.array(devs) * 1000; dcup = np.array(dcup) * 1000
    first_c = next((j for j, n in enumerate(ncon) if n), -1)
    print(f"throw {i} k0 {k0}: first contact step +{first_c}; ball dev (mm) at +5 {devs[5]:.1f} +10 {devs[10]:.1f} "
          f"+20 {devs[20]:.1f} +40 {devs[40]:.1f} | rec ball-cup dist at +5 {dcup[5]:.0f} +20 {dcup[20]:.0f} +59 {dcup[59]:.0f}  "
          f"replay ball-cup +59 {np.linalg.norm(data.qpos[7:10]-data.site_xpos[s_id])*1000:.0f}")
