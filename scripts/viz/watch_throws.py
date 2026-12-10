"""Watch full underhand tosses from 3-5 m and the arm moving to catch them (scripted IK, not yet RL).

Wide side view: thrower marker on the right, parabolic ball path drawn as a trail, arm on the left.

    python scripts/viz/watch_throws.py                         # interactive window (real time), new throw every ~2.5 s
    python scripts/viz/watch_throws.py --video runs/viz/toss.mp4   # record 6 throws, real time
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.throws import ThrowConfig, drag_accel, sample_throw  # noqa: E402
from catcher_test import Q_READY, catcher_pose, ik6_restarts  # noqa: E402
from throw_preview import PERCEPTION_DELAY  # noqa: E402

TILT_DEG, AIM_M = 20.0, 0.0


class Toss:
    """One throw: ball flies the parabola; after PERCEPTION_DELAY the arm moves to the catch pose."""

    def __init__(self, model, data, rng):
        self.m, self.d = model, data
        self.adr, self.vadr = model.joint("ball").qposadr[0], model.joint("ball").dofadr[0]
        self.bid = model.body("ball").id
        self.vmax = model.numeric("joint_max_vel").data
        while True:
            th = sample_throw(rng, ThrowConfig())
            p, R = catcher_pose(th, TILT_DEG, AIM_M)
            q, ep, er = ik6_restarts(model, data, p, R, rng)
            if ep < 0.005 and er < 5:
                break
        self.th, self.q_catch, self.trail = th, q, []
        mujoco.mj_resetData(model, data)
        data.qpos[:7] = Q_READY; data.ctrl[:] = Q_READY
        model.geom_size[model.geom("ball").id][0] = th["radius"]
        data.qpos[self.adr:self.adr + 3] = th["p0"]; data.qpos[self.adr + 3:self.adr + 7] = [1, 0, 0, 0]
        data.qvel[self.vadr:self.vadr + 3] = th["v0"]
        mujoco.mj_forward(model, data)

    def step(self):
        m, d, th = self.m, self.d, self.th
        if d.time > PERCEPTION_DELAY:
            d.ctrl[:] = d.ctrl + np.clip(self.q_catch - d.ctrl, -self.vmax * m.opt.timestep, self.vmax * m.opt.timestep)
        v = d.qvel[self.vadr:self.vadr + 3]
        d.xfrc_applied[self.bid, :3] = th["mass"] * drag_accel(v, th["cd"], th["radius"], th["mass"])
        mujoco.mj_step(m, d)
        if int(round(d.time / m.opt.timestep)) % 10 == 0:
            self.trail.append(d.qpos[self.adr:self.adr + 3].copy())

    def caught(self):
        return np.linalg.norm(self.d.qpos[self.adr:self.adr + 3] - self.d.site("cup_center").xpos) < 0.03


def draw_extras(scn, toss):
    """Thrower marker + ball trail into a mjvScene."""
    def add(gtype, size, pos, rgba, mat=np.eye(3)):
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype, np.asarray(size, float), np.asarray(pos, float),
                            mat.flatten(), np.asarray(rgba, np.float32))
        scn.ngeom += 1
    p0 = toss.th["p0"]
    add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.12, 0.65, 0], [p0[0] + 0.15, p0[1], 0.85], [0.9, 0.5, 0.3, 0.6])   # thrower
    add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.11, 0, 0], [p0[0] + 0.15, p0[1], 1.65], [0.9, 0.5, 0.3, 0.6])       # head
    for pt in toss.trail[::2]:
        add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], pt, [1, 1, 0.2, 0.8])


def side_camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [2.1, 0, 0.9]; cam.distance = 6.0; cam.azimuth = 90; cam.elevation = -8
    return cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene.xml")); data = mujoco.MjData(model)
    rng = np.random.default_rng(11)

    if a.video:
        import imageio.v3 as iio
        r = mujoco.Renderer(model, 720, 1280, max_geom=2000)
        frames, cam = [], side_camera()
        for k in range(a.n):
            toss = Toss(model, data, rng)
            steps = int((toss.th["T"] + 0.7) / model.opt.timestep)
            for i in range(steps):
                toss.step()
                if i % 8 == 0:                       # 2 ms steps -> 62.5 fps, real time
                    r.update_scene(data, camera=cam); draw_extras(r.scene, toss); frames.append(r.render())
            print(f"throw {k+1}: from {toss.th['p0'][0]:.1f} m, flight {toss.th['T']:.2f} s, "
                  f"arrives {np.linalg.norm(toss.th['v_arrive']):.1f} m/s -> {'CAUGHT' if toss.caught() else 'not caught'}")
        Path(a.video).parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(a.video, np.stack(frames), fps=62)
        print("wrote", a.video)
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [2.1, 0, 0.9]; viewer.cam.distance = 6.0; viewer.cam.azimuth = 90; viewer.cam.elevation = -8
        while viewer.is_running():
            toss = Toss(model, data, rng)
            t_end = toss.th["T"] + 1.0
            while viewer.is_running() and data.time < t_end:
                t0 = time.time()
                toss.step()
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    draw_extras(viewer.user_scn, toss)
                viewer.sync()
                time.sleep(max(0.0, model.opt.timestep - (time.time() - t0)))
            print("caught" if toss.caught() else "not caught")


if __name__ == "__main__":
    main()
