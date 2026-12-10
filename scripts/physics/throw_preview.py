"""Preview realistic underhand throws and check the arm can get the cup in front of each in time.

For each sampled throw:
  * ball speed / angle at release and on arrival (with drag)
  * IK: a joint pose that puts the cup centre on the catch point with the opening facing the ball
  * time the arm needs to move there from a ready pose at max joint speed, vs time available
Then plays a few throws with the arm moving to the IK pose (a simple scripted, non-learned catch).

    python scripts/physics/throw_preview.py --n 500 --video runs/viz/throws.mp4
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from catch.throws import ThrowConfig, drag_accel, sample_throw  # noqa: E402

PERCEPTION_DELAY = 0.15   # s before the ball's path is predictable enough to commit (tracking + latency)


def ik(model, data, q_init, p_goal, axis_goal, iters=200):
    """Damped least squares on cup_center position + cup axis direction. Returns q, pos err, axis err (deg)."""
    q = q_init.copy()
    site = model.site("cup_center").id
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    lo, hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
    for _ in range(iters):
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
        p = data.site_xpos[site]; z = data.site_xmat[site].reshape(3, 3)[:, 2]
        e_p = p_goal - p
        e_r = np.cross(z, axis_goal)                  # rotation that turns the cup axis toward the goal
        mujoco.mj_jacSite(model, data, jp, jr, site)
        J = np.vstack([jp[:, :7], 0.3 * jr[:, :7]])
        e = np.concatenate([e_p, 0.3 * e_r])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q = np.clip(q + dq, lo + 1e-3, hi - 1e-3)
        if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
            break
    ang = np.degrees(np.arccos(np.clip(z @ axis_goal, -1, 1)))
    return q, np.linalg.norm(e_p), ang


def ik_restarts(model, data, q_seed, p_goal, axis_goal, rng, tries=6):
    best = None
    lo, hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
    for k in range(tries):
        q0 = q_seed if k == 0 else q_seed + rng.normal(0, 0.5, 7)
        q, ep, ea = ik(model, data, np.clip(q0, lo, hi), p_goal, axis_goal)
        if best is None or ep + 0.001 * ea < best[1] + 0.001 * best[2]:
            best = (q, ep, ea)
        if ep < 0.002 and ea < 3:
            break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--foam", action="store_true", help="model a foam-lined cup (very damped contact)")
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene.xml"))
    data = mujoco.MjData(model)
    vmax = model.numeric("joint_max_vel").data
    cup_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("cup_col")}
    if a.foam:
        for i in cup_geoms:
            model.geom_solref[i] = [-20000, -200]   # mixed with the ball: COR ~0.25
        print("foam-lined cup: ON")
    rng = np.random.default_rng(a.seed)
    cfg = ThrowConfig()

    # ready pose: cup in the middle of the catch box, facing a typical incoming ball
    mid = np.array([np.mean(cfg.target_x), 0.0, np.mean(cfg.target_z)])
    q_ready, e, ang = ik(model, data, np.array([0, 0.6, 0, 1.2, 0, 0, 0.0]), mid, np.array([0.6, 0, 0.8]) / 1.0)
    print(f"ready pose q = {np.round(q_ready, 3)}  (pos err {e*1000:.1f} mm, axis err {ang:.1f} deg)")

    rows = []
    for _ in range(a.n):
        th = sample_throw(rng, cfg)
        axis = -th["v_arrive"] / np.linalg.norm(th["v_arrive"])
        q, ep, ea = ik_restarts(model, data, q_ready, th["target"], axis, rng)
        t_move = np.max(np.abs(q - q_ready) / vmax)
        t_avail = th["T"] - PERCEPTION_DELAY
        rows.append(dict(v0=np.linalg.norm(th["v0"]), va=np.linalg.norm(th["v_arrive"]),
                         angle=np.degrees(np.arccos(-th["v_arrive"][2] / np.linalg.norm(th["v_arrive"]))),
                         apex=th["p0"][2] + th["v0"][2] ** 2 / 19.62, T=th["T"], ep=ep, ea=ea,
                         t_move=t_move, slack=t_avail - t_move, th=th, q=q))
    f = lambda k: np.array([r[k] for r in rows])
    reach = (f("ep") < 0.005) & (f("ea") < 10)
    timely = f("slack") > 0
    print(f"\n{a.n} throws from {cfg.release_x[0]}-{cfg.release_x[1]} m away:")
    for k, label, unit in [("v0", "release speed", "m/s"), ("va", "arrival speed", "m/s"),
                           ("angle", "arrival angle from vertical", "deg"), ("apex", "apex height", "m"),
                           ("T", "flight time", "s"), ("t_move", "arm move time at max joint speed", "s")]:
        v = f(k); print(f"  {label:34s} {v.min():5.2f} / {np.median(v):5.2f} / {v.max():5.2f} {unit}  (min/median/max)")
    print(f"  reachable with cup facing the ball:  {reach.mean()*100:5.1f}%")
    print(f"  reachable AND in time:               {(reach & timely).mean()*100:5.1f}%  "
          f"(assumes {PERCEPTION_DELAY*1000:.0f} ms before the arm can commit)")

    if a.video:
        renderer = mujoco.Renderer(model, 720, 1280)
        cam = mujoco.MjvCamera(); cam.lookat[:] = [1.2, 0, 0.8]; cam.distance = 3.2; cam.azimuth = -120; cam.elevation = -12
        frames = []
        adr, vadr = model.joint("ball").qposadr[0], model.joint("ball").dofadr[0]
        bid = model.body("ball").id
        for r in [r for r in rows if r["ep"] < 0.005][:6]:
            th = r["th"]
            mujoco.mj_resetData(model, data)
            data.qpos[:7] = q_ready; data.ctrl[:] = q_ready
            data.qpos[adr:adr + 3] = th["p0"]; data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
            data.qvel[vadr:vadr + 3] = th["v0"]
            model.geom_size[model.geom("ball").id][0] = th["radius"]
            dmin, touched = 1e9, False
            for i in range(int((th["T"] + 0.6) / model.opt.timestep)):
                if data.time > PERCEPTION_DELAY:      # scripted "catch": go to IK pose, rate-limited
                    step = vmax * model.opt.timestep
                    data.ctrl[:] = data.ctrl + np.clip(r["q"] - data.ctrl, -step, step)
                v = data.qvel[vadr:vadr + 3]
                data.xfrc_applied[bid, :3] = th["mass"] * drag_accel(v, th["cd"], th["radius"], th["mass"])
                mujoco.mj_step(model, data)
                dmin = min(dmin, np.linalg.norm(data.qpos[adr:adr + 3] - data.site("cup_center").xpos))
                touched |= any(data.contact[k].geom1 in cup_geoms or data.contact[k].geom2 in cup_geoms for k in range(data.ncon))
                if i % 8 == 0:
                    renderer.update_scene(data, camera=cam); frames.append(renderer.render())
            ball = data.qpos[adr:adr + 3]; c = data.site("cup_center").xpos
            ok = np.linalg.norm(ball - c) < 0.02
            why = "IN CUP" if ok else ("bounced out" if touched and dmin < 0.03 else ("hit rim/cup" if touched else f"missed (closest {dmin*1000:.0f} mm)"))
            print(f"  scripted catch: arrive {r['va']:.1f} m/s, closest {dmin*1000:5.1f} mm -> {why}")
        import imageio.v3 as iio
        Path(a.video).parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(a.video, np.stack(frames), fps=62)
        print("wrote", a.video)


if __name__ == "__main__":
    main()
