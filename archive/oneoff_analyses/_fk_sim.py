import json, numpy as np, mujoco
d0 = json.load(open("runs/_fk_real.json"))
m = mujoco.MjModel.from_xml_path("models/scene_v2t.xml"); d = mujoco.MjData(m)
def fk(q):
    d.qpos[:7] = q; mujoco.mj_kinematics(m, d)
    out = {}
    for b in ["link7", "flange_link"]:
        i = m.body(b).id; out[b] = d.xpos[i].copy()
    return out
print("controller flange xyz:", np.round(d0["flange"][:3], 4))
for name, q in [("as reported", d0["q"])]:
    for b, p in fk(np.array(q)).items(): print(f"  sim {b:12s} xyz: {np.round(p,4)}")
# try per-joint sign flips to see if any convention matches better
best = []
import itertools
for signs in itertools.product([1, -1], repeat=7):
    p = fk(np.array(d0["q"]) * np.array(signs))["link7"]
    best.append((np.linalg.norm(p - np.array(d0["flange"][:3])), signs))
best.sort()
for e, s in best[:4]: print(f"  sign pattern {s}: link7 error {e*100:.1f} cm")
from scipy.spatial.transform import Rotation as Rot
Rc = Rot.from_euler("xyz", d0["flange"][3:]).as_matrix()
for s in (1, -1):
    q = np.array(d0["q"]); q[6] *= s; fk(q)
    R = d.xmat[m.body("link7").id].reshape(3, 3)
    ang = np.degrees(np.arccos(np.clip((np.trace(R.T @ Rc) - 1) / 2, -1, 1)))
    print(f"  J7 sign {s:+d}: orientation error {ang:.2f} deg")
