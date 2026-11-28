"""Scripted catches with the hooded catcher (v2): hood on the far side from the thrower.

Catcher pose (full 6D IK): local +x (hood side) points along the ball's horizontal travel direction;
the bowl axis is tilted toward the thrower by `tilt`. The cup is placed so the ball's predicted path
passes through the bowl's rest point shifted `aim` mm toward the hood.

    python scripts/physics/catcher_test.py --n 20                  # sweep tilt x aim
    python scripts/physics/catcher_test.py --n 3 --tilt 20 --aim 0 --video runs/catcher_v2.mp4
"""
import argparse
import itertools
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.throws import ThrowConfig, drag_accel, sample_throw  # noqa: E402
from throw_preview import PERCEPTION_DELAY  # noqa: E402

Q_READY = np.array([0, -0.879, 0, 0.381, 0, 0, -0.146])


def ik6(model, data, q0, p_goal, R_goal, iters=300):
    q = q0.copy(); site = model.site("cup_center").id
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    lo, hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
    for _ in range(iters):
        data.qpos[:7] = q; mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
        R = data.site_xmat[site].reshape(3, 3)
        e_p = p_goal - data.site_xpos[site]
        e_r = 0.5 * sum(np.cross(R[:, k], R_goal[:, k]) for k in range(3))
        mujoco.mj_jacSite(model, data, jp, jr, site)
        J = np.vstack([jp[:, :7], 0.3 * jr[:, :7]]); e = np.concatenate([e_p, 0.3 * e_r])
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), lo + 1e-3, hi - 1e-3)
        if np.linalg.norm(e_p) < 1e-4 and np.linalg.norm(e_r) < 1e-3:
            break
    return q, np.linalg.norm(e_p), np.degrees(np.linalg.norm(e_r))


def ik6_restarts(model, data, p, R, rng, tries=8):
    best = None
    for k in range(tries):
        q0 = Q_READY if k == 0 else np.clip(Q_READY + rng.normal(0, 0.6, 7), model.jnt_range[:7, 0], model.jnt_range[:7, 1])
        q, ep, er = ik6(model, data, q0, p, R)
        if best is None or ep + 0.002 * er < best[1] + 0.002 * best[2]:
            best = (q, ep, er)
        if ep < 0.002 and er < 2:
            break
    return best


def catcher_pose(th, tilt_deg, aim_m):
    v = th["v_arrive"]; vh = np.array([v[0], v[1], 0.0]); xh = vh / np.linalg.norm(vh)   # hood direction
    t = np.radians(tilt_deg)
    z = np.cos(t) * np.array([0, 0, 1.0]) - np.sin(t) * xh      # tilt the bowl toward the thrower
    x = xh - (xh @ z) * z; x /= np.linalg.norm(x); y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    p = th["target"] - aim_m * x                                  # cup shifted so the ball lands nearer the hood
    return p, R


def trial(model, data, th, q_catch, cup_geoms, frames=None, renderer=None, cam=None):
    adr, vadr, bid = model.joint("ball").qposadr[0], model.joint("ball").dofadr[0], model.body("ball").id
    vmax = model.numeric("joint_max_vel").data; dt = model.opt.timestep
    mujoco.mj_resetData(model, data)
    data.qpos[:7] = Q_READY; data.ctrl[:] = Q_READY
    model.geom_size[model.geom("ball").id][0] = th["radius"]
    data.qpos[adr:adr + 3] = th["p0"]; data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]; data.qvel[vadr:vadr + 3] = th["v0"]
    touched = False
    for i in range(int((th["T"] + 1.0) / dt)):
        if data.time > PERCEPTION_DELAY:
            data.ctrl[:] = data.ctrl + np.clip(q_catch - data.ctrl, -vmax * dt, vmax * dt)
        v = data.qvel[vadr:vadr + 3]
        data.xfrc_applied[bid, :3] = th["mass"] * drag_accel(v, th["cd"], th["radius"], th["mass"])
        mujoco.mj_step(model, data)
        touched |= any(data.contact[k].geom1 in cup_geoms or data.contact[k].geom2 in cup_geoms for k in range(data.ncon))
        if renderer is not None and data.time > th["T"] - 0.3 and i % 2 == 0:
            renderer.update_scene(data, camera=cam); frames.append(renderer.render())
    return np.linalg.norm(data.qpos[adr:adr + 3] - data.site("cup_center").xpos) < 0.03, touched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tilt", type=float, nargs="*", default=[0, 20, 40])
    ap.add_argument("--aim", type=float, nargs="*", default=[-20, 0, 20], help="mm toward the hood")
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--scene", type=str, default="models/scene.xml")
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--condim", type=int, default=None)
    ap.add_argument("--err", type=float, nargs="*", default=[0.0],
                    help="aiming error: random offset (cm, per axis, Gaussian sigma) added to where the catcher is placed")
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(str(ROOT / a.scene))
    if a.condim:
        model.geom_condim[:] = a.condim
    if a.dt:
        model.opt.timestep = a.dt
    data = mujoco.MjData(model)
    cup_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("cup_col")}
    rng = np.random.default_rng(7)
    throws = [sample_throw(rng, ThrowConfig()) for _ in range(a.n)]
    print(f"{a.n} throws from 3-5 m, arrival median {np.median([np.linalg.norm(t['v_arrive']) for t in throws]):.1f} m/s")
    renderer = mujoco.Renderer(model, 720, 1280) if a.video else None
    frames = []
    for tilt, aim, err in itertools.product(a.tilt, a.aim, a.err):
        caught = touched = reach = 0
        erng = np.random.default_rng(123)
        for th in throws:
            p, R = catcher_pose(th, tilt, aim / 1000)
            p = p + erng.normal(size=3) * err / 100
            q, ep, er = ik6_restarts(model, data, p, R, rng)
            if ep > 0.005 or er > 5:
                continue
            reach += 1
            cam = None
            if renderer is not None:
                cam = mujoco.MjvCamera(); cam.lookat[:] = th["target"]; cam.distance = 1.0; cam.azimuth = -70; cam.elevation = -12
            c, t = trial(model, data, th, q, cup_geoms, frames, renderer, cam)
            caught += c; touched += t
        print(f"  tilt {tilt:4.0f} deg, aim {aim:+4.0f} mm, error {err:.0f} cm:  reachable {reach:2d}/{a.n}  touched {touched:2d}  CAUGHT {caught:2d}/{reach}")
    if a.video:
        import imageio.v3 as iio
        Path(a.video).parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(a.video, np.stack(frames), fps=25)
        print("wrote", a.video, "(10x slow motion)")


if __name__ == "__main__":
    main()
