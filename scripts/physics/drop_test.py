"""Drop tennis balls into the cup (arm held upright) and report which ones stay in.

Checks the cup collision model and ball contact tuning before any RL.
    python scripts/physics/drop_test.py               # table of results
    python scripts/physics/drop_test.py --video out.mp4   # also record the drops (needs imageio[ffmpeg])
    python scripts/physics/drop_test.py --scene models/scene_star.xml   # another cup
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parents[2] / "models/scene.xml"


def run_drop(model, data, offset_m, height_m, frames=None, renderer=None):
    mujoco.mj_resetData(model, data)
    data.ctrl[:] = 0.0                                    # hold all joints at 0 (upright)
    for _ in range(300):                                  # settle the arm with the ball parked far away
        data.qpos[model.joint("ball").qposadr[0]:][:3] = [2.0, 2.0, 0.5]
        mujoco.mj_step(model, data)
    center = data.site("cup_center").xpos.copy()
    rim_z = data.site("cup_rim").xpos[2]
    adr = model.joint("ball").qposadr[0]
    vadr = model.joint("ball").dofadr[0]
    data.qpos[adr:adr + 3] = center + np.array([offset_m, 0.0, height_m])
    data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    data.qvel[vadr:vadr + 6] = 0.0
    for i in range(int(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        if renderer is not None and i % 17 == 0:
            renderer.update_scene(data, camera="side")
            frames.append(renderer.render())
    ball = data.qpos[adr:adr + 3]
    dist = np.linalg.norm(ball - center)
    caught = dist < 0.02 and ball[2] < rim_z
    return caught, dist, ball[2] - center[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=str, default=None)
    ap.add_argument("--scene", type=str, default=str(SCENE))
    args = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(args.scene)
    data = mujoco.MjData(model)
    renderer, frames = (mujoco.Renderer(model, 720, 1280), []) if args.video else (None, None)
    print(f"model: {model.nbody} bodies, {model.ngeom} geoms, timestep {model.opt.timestep}s")
    print(f"{'drop height':>11} {'offset':>7}  result   final dist  dz from rest")
    for h in (0.3, 1.0):
        for off_mm in (0, 2, 4, 6, 8, 12, 20):
            caught, dist, dz = run_drop(model, data, off_mm / 1000, h, frames, renderer)
            print(f"{h:>10.1f}m {off_mm:>5}mm  {'CAUGHT' if caught else 'missed'}  {dist*1000:8.1f}mm  {dz*1000:+8.1f}mm")
    if args.video:
        import imageio.v3 as iio
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(args.video, np.stack(frames), fps=30)
        print("wrote", args.video)


if __name__ == "__main__":
    main()
