"""Where do 'lost' throws go? Exact replica of scripts/catcher_test.trial (arm starts at Q_READY, moves in at its speed
limit after the perception delay), with tracing in the catcher frame.
    python design/legacy/bounce_trace.py models/scene_h1.xml --tilt 15 --aim -20 --err 0
"""
import argparse, sys
from pathlib import Path
import mujoco, numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path[:0] = [str(d) for d in (HERE.parents[1] / "scripts").iterdir() if d.is_dir()]
from fasteval import ROOT, aim_errors, make_throws, catcher_pose, ik6_restarts, full_trial, drag_accel
from catcher_test import Q_READY, PERCEPTION_DELAY
from objective import load
ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--tilt", type=float, default=15)
ap.add_argument("--aim", type=float, default=-20); ap.add_argument("--err", type=float, default=0.0)
a = ap.parse_args()
m = load(ROOT / a.scene, "stiff"); d = mujoco.MjData(m)
cup = {i for i in range(m.ngeom) if m.geom(i).name.startswith("cup_col")}
adr, vadr, bid, ball_g = m.joint("ball").qposadr[0], m.joint("ball").dofadr[0], m.body("ball").id, m.geom("ball").id
cb, cs = m.body("cup").id, m.site("cup_center").id
vmax = m.numeric("joint_max_vel").data; dt = m.opt.timestep
throws, errs = make_throws(60, seed=99), aim_errors(60, seed=321)
cat = {}
for k, th in enumerate(throws):
    p, R = catcher_pose(th, a.tilt, a.aim / 1000); p = p + errs[k] * a.err / 100
    q, ep, er = ik6_restarts(m, d, p, R, np.random.default_rng(1000 + k))
    if ep > 0.005 or er > 5:
        continue
    ok, _ = full_trial(m, d, th, q, cup)
    if ok:
        continue
    mujoco.mj_resetData(m, d); d.qpos[:7] = Q_READY; d.ctrl[:] = Q_READY
    m.geom_size[ball_g][0] = th["radius"]
    d.qpos[adr:adr + 3] = th["p0"]; d.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]; d.qvel[vadr:vadr + 3] = th["v0"]
    near, left, arm_err_at_arrival = False, False, None
    for i in range(int((th["T"] + 1.0) / dt)):
        if d.time > PERCEPTION_DELAY:
            d.ctrl[:] = d.ctrl + np.clip(q - d.ctrl, -vmax * dt, vmax * dt)
        d.xfrc_applied[bid, :3] = th["mass"] * drag_accel(d.qvel[vadr:vadr + 3], th["cd"], th["radius"], th["mass"])
        mujoco.mj_step(m, d)
        dist = np.linalg.norm(d.qpos[adr:adr + 3] - d.site_xpos[cs])
        if arm_err_at_arrival is None and dist < 0.10:
            arm_err_at_arrival = float(np.abs(d.qpos[:7] - q).max())
        near |= dist < 0.08; left |= near and dist > 0.15
    loc = d.xmat[cb].reshape(3, 3).T @ (d.qpos[adr:adr + 3] - d.xpos[cb])
    dist = np.linalg.norm(d.qpos[adr:adr + 3] - d.site_xpos[cs])
    kind = "never came near" if not near else ("left the catcher" if left else f"inside, {dist*1000:.0f} mm from rest point")
    cat.setdefault(kind.split(",")[0], []).append(k)
    arm = "n/a" if arm_err_at_arrival is None else f"{np.degrees(arm_err_at_arrival):.1f} deg"
    print(f"  throw {k:2d}: {kind:38s} end pos (catcher frame) ({loc[0]*1000:5.0f},{loc[1]*1000:5.0f},{loc[2]*1000:5.0f}) mm | arm still {arm} from target at arrival")
print({k: len(v) for k, v in cat.items()})
