"""Test the 'catch, then scoop with the wrist' strategy on a rigid PLA cup with 3-5 m throws.

The arm meets the ball with the cup facing it (IK, rate-limited at max joint speed). Joint 7 tilts the cup
(its axis is perpendicular to the cup axis), so the scoop = drive joint 7 to a limit at full speed:
  --mode contact : start the scoop the moment the ball first touches the cup
  --mode early   : start the scoop 50 ms before the predicted arrival
Reports, per throw, whether the ball ends in the cup and how long it was in contact before leaving.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.throws import ThrowConfig, drag_accel, sample_throw  # noqa: E402
from throw_preview import PERCEPTION_DELAY, ik_restarts  # noqa: E402


def trial(model, data, th, q_catch, q_ready, scoop_dir, mode, cup_geoms, frames=None, renderer=None, cam=None):
    adr, vadr, bid = model.joint("ball").qposadr[0], model.joint("ball").dofadr[0], model.body("ball").id
    vmax = model.numeric("joint_max_vel").data
    dt = model.opt.timestep
    mujoco.mj_resetData(model, data)
    data.qpos[:7] = q_ready; data.ctrl[:] = q_ready
    data.qpos[adr:adr + 3] = th["p0"]; data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    data.qvel[vadr:vadr + 3] = th["v0"]
    target = q_catch.copy()
    t_contact, t_leave, scooping = None, None, False
    for _ in range(int((th["T"] + 0.8) / dt)):
        if data.time > PERCEPTION_DELAY:
            step = vmax * dt
            data.ctrl[:] = data.ctrl + np.clip(target - data.ctrl, -step, step)
        touching = any(data.contact[k].geom1 in cup_geoms or data.contact[k].geom2 in cup_geoms for k in range(data.ncon))
        if touching and t_contact is None:
            t_contact = data.time
        if t_contact is not None and not touching and t_leave is None and np.linalg.norm(
                data.qpos[adr:adr + 3] - data.site("cup_center").xpos) > 0.04:
            t_leave = data.time
        start = (mode == "contact" and t_contact is not None) or (mode == "early" and data.time > th["T"] - 0.05)
        if scoop_dir and start and not scooping:
            scooping = True
            target[6] = model.jnt_range[6, 1 if scoop_dir > 0 else 0]
        v = data.qvel[vadr:vadr + 3]
        data.xfrc_applied[bid, :3] = th["mass"] * drag_accel(v, th["cd"], th["radius"], th["mass"])
        mujoco.mj_step(model, data)
        if renderer is not None and data.time > th['T'] - 0.35 and int(round(data.time / dt)) % 2 == 0:
            renderer.update_scene(data, camera=cam); frames.append(renderer.render())
    in_cup = np.linalg.norm(data.qpos[adr:adr + 3] - data.site("cup_center").xpos) < 0.03
    dwell = (t_leave - t_contact) * 1000 if (t_contact is not None and t_leave is not None) else None
    return in_cup, t_contact is not None, dwell, np.degrees(data.qpos[6] - q_catch[6])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--video", type=str, default=None, help="slow-motion video of the first 3 throws, no-scoop vs scoop")
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene.xml")); data = mujoco.MjData(model)
    cup_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("cup_col")}
    rng = np.random.default_rng(3)
    q_ready = np.array([0, -0.879, 0, 0.381, 0, 0, -0.146])
    throws = []
    while len(throws) < a.n:
        th = sample_throw(rng, ThrowConfig())
        d = th["v_arrive"] / np.linalg.norm(th["v_arrive"])
        q, ep, ea = ik_restarts(model, data, q_ready, th["target"], -d, rng)
        if ep < 0.003 and ea < 5:
            throws.append((th, q))
    print(f"{a.n} reachable throws, arrival {np.median([np.linalg.norm(t['v_arrive']) for t, _ in throws]):.1f} m/s median")
    for label, sdir, mode in [("no scoop (baseline)", 0, "contact"), ("scoop on contact, +", +1, "contact"),
                              ("scoop on contact, -", -1, "contact"), ("scoop 50 ms early, +", +1, "early"),
                              ("scoop 50 ms early, -", -1, "early")]:
        res = [trial(model, data, th, q, q_ready, sdir, mode, cup_geoms) for th, q in throws]
        caught = sum(r[0] for r in res); touched = sum(r[1] for r in res)
        dw = [r[2] for r in res if r[2] is not None]
        print(f"  {label:22s} caught {caught:2d}/{a.n}   touched cup {touched:2d}/{a.n}   "
              f"ball in contact/inside before leaving: median {np.median(dw) if dw else float('nan'):5.1f} ms")
    if a.video:
        render(model, data, throws, a.video, cup_geoms)


def render(model, data, throws, path, cup_geoms):
    import imageio.v3 as iio
    renderer = mujoco.Renderer(model, 720, 1280)
    frames = []
    for th, q in throws[:3]:
        cam = mujoco.MjvCamera(); cam.lookat[:] = th["target"]; cam.distance = 0.9; cam.azimuth = -60; cam.elevation = -15
        for sdir, mode in [(0, "contact"), (+1, "contact")]:
            trial(model, data, th, q, np.array([0, -0.879, 0, 0.381, 0, 0, -0.146]), sdir, mode, cup_geoms, frames, renderer, cam)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(frames), fps=25)   # recorded every 4 ms -> 10x slow motion
    print("wrote", path)


if __name__ == "__main__":
    main()
