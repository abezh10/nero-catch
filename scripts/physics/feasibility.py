"""Can a rigid PLA cup catch, if the arm 'gives' with the ball?

1. Bounce-out threshold: drop the ball straight into a stationary cup at increasing speeds.
   Relative impact speed is what matters, so this is the max ball-vs-cup speed PLA can hold.
2. For sampled 3-5 m throws: IK pose at the catch point, then the fastest the cup can move along
   the ball's direction within joint speed limits. Needed: arrival speed - cup speed < threshold.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.throws import ThrowConfig, sample_throw  # noqa: E402
from throw_preview import ik_restarts  # noqa: E402

model = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene.xml")); data = mujoco.MjData(model)
adr, vadr = model.joint("ball").qposadr[0], model.joint("ball").dofadr[0]
vmax = model.numeric("joint_max_vel").data


def held(v_impact, offset=0.0):
    mujoco.mj_resetData(model, data); data.ctrl[:] = 0
    for _ in range(300):
        data.qpos[adr:adr + 3] = [2, 2, 0.5]; mujoco.mj_step(model, data)
    c = data.site("cup_center").xpos.copy()
    data.qpos[adr:adr + 3] = c + [offset, 0, 0.05]; data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    data.qvel[vadr:vadr + 6] = 0; data.qvel[vadr + 2] = -v_impact
    for _ in range(int(1.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return np.linalg.norm(data.qpos[adr:adr + 3] - data.site("cup_center").xpos) < 0.02


print("1) stationary rigid cup, ball dropped straight in:")
speeds = np.arange(1.0, 5.01, 0.25)
res = {v: [held(v, o) for o in (0.0, 0.002, 0.004, 0.006)] for v in speeds}
for v in speeds:
    print(f"   impact {v:4.2f} m/s: held {sum(res[v])}/4")
ok_speeds = [v for v in speeds if all(res[v])]
v_thresh = max([v for v in speeds if all(all(res[u]) for u in speeds if u <= v)], default=0.0)
print(f"   -> PLA cup reliably holds the ball up to ~{v_thresh:.2f} m/s relative impact speed")

print("\n2) 3-5 m throws: can the arm move the cup fast enough along the ball's path?")
rng = np.random.default_rng(0); cfg = ThrowConfig()
q_ready = np.array([0, -0.879, 0, 0.381, 0, 0, -0.146])
jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
site = model.site("cup_center").id
rows = []
for _ in range(300):
    th = sample_throw(rng, cfg)
    va = th["v_arrive"]; d = va / np.linalg.norm(va)
    q, ep, ea = ik_restarts(model, data, q_ready, th["target"], -d, rng)
    if ep > 0.005 or ea > 10:
        rows.append((np.linalg.norm(va), np.nan)); continue
    data.qpos[:7] = q; mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
    mujoco.mj_jacSite(model, data, jp, jr, site)
    u_max = float(np.sum(vmax * np.abs(jp[:, :7].T @ d)))   # best cup speed along d under joint speed box
    rows.append((np.linalg.norm(va), u_max))
rows = np.array(rows); reach = ~np.isnan(rows[:, 1])
va, u = rows[reach, 0], rows[reach, 1]
rel = va - u
print(f"   arrival speed (all throws)     {np.percentile(rows[:,0],5):.2f} / {np.median(rows[:,0]):.2f} / {np.percentile(rows[:,0],95):.2f} m/s (p5/median/p95)")
print(f"   reachable facing the ball      {reach.mean()*100:.0f}%")
print(f"   max cup 'give' speed at pose   {np.percentile(u,5):.2f} / {np.median(u):.2f} / {np.percentile(u,95):.2f} m/s")
print(f"   best-case relative impact      {np.percentile(rel,5):.2f} / {np.median(rel):.2f} / {np.percentile(rel,95):.2f} m/s")
print(f"   relative impact < {v_thresh:.2f} m/s      {np.mean(rel < v_thresh)*100:.0f}% of reachable throws "
      f"({np.mean(rel < v_thresh)*reach.mean()*100:.0f}% of all) at FULL joint speed")
