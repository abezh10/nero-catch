"""Independent check: does the ball pass through the v3 roof / a v2t wall in sim (MuJoCo C and MJX), per ball stiffness?"""
import os; os.environ["JAX_PLATFORMS"] = "cpu"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, mujoco, jax, jax.numpy as jp
from mujoco import mjx
Q = np.array([0, -0.879, 0, 0.381, 0, 0, -0.146])
def run(scene, solref, target_local, dir_local, v=6.7, use_mjx=False):
    m = mujoco.MjModel.from_xml_path(scene); bg = m.geom("ball").id
    m.geom_solref[bg] = solref; m.opt.gravity[:] = 0
    m.body_gravcomp[:] = 1
    d = mujoco.MjData(m); d.qpos[:7] = Q; d.ctrl[:7] = Q; mujoco.mj_forward(m, d)
    cb = m.body("cup").id; R = d.xmat[cb].reshape(3, 3); p0 = d.xpos[cb]
    tgt = p0 + R @ np.array(target_local); u = R @ (np.array(dir_local) / np.linalg.norm(dir_local))
    adr = m.jnt_qposadr[m.joint("ball").id]; vadr = m.jnt_dofadr[m.joint("ball").id]
    d.qpos[adr:adr+3] = tgt - u * 0.06; d.qvel[vadr:vadr+3] = u * v; mujoco.mj_forward(m, d)
    traj = []
    if use_mjx:
        mx = mjx.put_model(m); dx = mjx.put_data(m, d); stp = jax.jit(mjx.step)
        for _ in range(60): dx = stp(mx, dx); traj.append(np.array(dx.qpos[adr:adr+3]))
    else:
        for _ in range(60): mujoco.mj_step(m, d); traj.append(d.qpos[adr:adr+3].copy())
    loc = [(R.T @ (q - p0)) for q in traj]
    # signed progress along the shot direction past the target surface point (+ = went through)
    s = [float((q - tgt) @ u) for q in traj]
    return max(s), loc[-1]
cases = [("v3 roof, from above (cup -z)", "models/scene_v3.xml", [10, 0, 0.207], [0, 0, -1]),
         ("v3 hood wall, from outside (+x side, -x dir)", "models/scene_v3.xml", [0.052, 0, 0.15], [-1, 0, 0]),
         ("v2t hood, from outside", "models/scene_v2t.xml", [0.06, 0, 0.12], [-1, 0, 0])]
cases[0] = ("v3 roof, from above (cup -z)", "models/scene_v3.xml", [0.01, 0, 0.207], [0, 0, -1])
for lab, sc, t, dirn in cases:
    for sr in ([-20000, -28], [-150000, -71]):
        for mj in (False, True):
            dmax, last = run(sc, sr, t, dirn, use_mjx=mj)
            # ball centre must stay >= radius (33.5 mm) on the near side; beyond -> went into/through the wall
            print(f"{lab:46s} solref {sr[0]:>7d} {'MJX' if mj else 'C  '}: centre came within {1000*(-dmax):6.1f} mm of the surface "
                  f"({'THROUGH' if dmax > 0.0 else 'bounced'}), final local pos {np.round(last*1000,0)} mm", flush=True)
