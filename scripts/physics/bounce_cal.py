"""Calibrate tennis-ball bounciness: ITF drop test (254 cm onto a hard floor -> 135-147 cm rebound).

    python scripts/physics/bounce_cal.py                    # current model value
    python scripts/physics/bounce_cal.py --sweep            # rebound height vs ball damping
    python scripts/physics/bounce_cal.py --stiff --sweep    # the same for the training env's stiff contact
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parents[2] / "models/scene.xml"


def rebound(model, data, h0=2.54):
    mujoco.mj_resetData(model, data)
    adr, vadr = model.joint("ball").qposadr[0], model.joint("ball").dofadr[0]
    r = model.geom("ball").size[0]
    data.qpos[adr:adr + 3] = [1.5, 1.5, h0 + r]            # away from the arm
    data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    data.qvel[vadr:vadr + 6] = 0
    hit, peak = False, 0.0
    for _ in range(int(3.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        z, vz = data.qpos[adr + 2] - r, data.qvel[vadr + 2]
        if not hit and z < 0.01 and vz > 0:
            hit = True
        if hit:
            peak = max(peak, z)
            if vz < 0 and peak > 0.05:
                break
    return peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--dt", type=float, default=None, help="override physics timestep")
    ap.add_argument("--scene", default=str(SCENE))
    ap.add_argument("--stiff", action="store_true", help="the stiff ball contact the training env uses (cam_env.BALL_K/BALL_DAMP)")
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(a.scene)
    if a.dt:
        model.opt.timestep = a.dt
    data = mujoco.MjData(model)
    g = model.geom("ball").id
    if a.stiff:
        sys.path.insert(0, str(SCENE.parents[1]))
        from catch.cam_env import BALL_K, BALL_DAMP
        model.geom_solref[g] = [-BALL_K, -BALL_DAMP]
    print("ball solref", model.geom_solref[g], "floor solref", model.geom_solref[model.geom("floor").id])
    h = rebound(model, data)
    print(f"current: rebound {h*100:.0f} cm (target 135-147 cm), COR {np.sqrt(h/2.54):.3f} (target 0.73-0.76)")
    if a.sweep:
        k = -model.geom_solref[g][0]
        for b in ((30, 40, 50, 60, 71, 85, 100, 120, 140) if a.stiff else (8, 12, 16, 20, 24, 28, 32, 40)):
            model.geom_solref[g] = [-k, -b]
            h = rebound(model, data)
            print(f"  damping {b:3d}: rebound {h*100:5.1f} cm  COR {np.sqrt(h/2.54):.3f}")


if __name__ == "__main__":
    main()
