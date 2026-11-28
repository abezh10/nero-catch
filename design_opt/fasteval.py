"""Fast scripted catch evaluation (static catcher placed by 6-D IK), same protocol as scripts/physics/catcher_test.py.

Differences vs catcher_test.trial (validated in design_opt/launch/validate.sh):
  * the arm starts AT the IK pose (catcher_test drives it there rate-limited; it arrives well before the ball)
  * the ball's flight is integrated with the same drag model up to 0.12 s before arrival, then simulated
  * early exit: fail if the ball is >0.35 m from the cup or below 5 cm; caught if it sits within 3 cm of
    cup_center at low speed for 0.25 s (or at the 1 s timeout, like catcher_test)
  * IK restarts use a per-(setting, throw) seeded RNG so every design sees identical throws / aim errors
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.throws import ThrowConfig, drag_accel, fly, sample_throw  # noqa: E402
from catcher_test import catcher_pose, ik6_restarts, trial as full_trial  # noqa: E402

T_PRE = 0.12


def make_throws(n, seed=7):
    rng = np.random.default_rng(seed)
    return [sample_throw(rng, ThrowConfig()) for _ in range(n)]


def aim_errors(n, seed=123):
    """Unit-sigma 3-D aim error per throw (scaled by err_cm at use) - same draws for every design."""
    return np.random.default_rng(seed).normal(size=(n, 3))


def fast_trial(model, data, th, q, max_after=1.0):
    adr, vadr, bid = model.joint("ball").qposadr[0], model.joint("ball").dofadr[0], model.body("ball").id
    site = model.site("cup_center").id
    dt = model.opt.timestep
    mujoco.mj_resetData(model, data)
    data.qpos[:7] = q; data.ctrl[:] = q
    model.geom_size[model.geom("ball").id][0] = th["radius"]
    t0 = max(th["T"] - T_PRE, 0.0)
    traj, v = fly(th["p0"], th["v0"], t0, th["cd"], th["radius"], th["mass"], dt)
    data.qpos[adr:adr + 3] = traj[-1]; data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]; data.qvel[vadr:vadr + 3] = v
    mujoco.mj_forward(model, data)
    still = 0.0
    nsteps = int((T_PRE + max_after) / dt)
    for i in range(nsteps):
        vb = data.qvel[vadr:vadr + 3]
        data.xfrc_applied[bid, :3] = th["mass"] * drag_accel(vb, th["cd"], th["radius"], th["mass"])
        mujoco.mj_step(model, data)
        if i % 5:
            continue
        pb = data.qpos[adr:adr + 3]
        d = np.linalg.norm(pb - data.site_xpos[site])
        if data.time > T_PRE + 0.05 and (d > 0.35 or pb[2] < 0.05):
            return False
        if d < 0.03 and np.linalg.norm(data.qvel[vadr:vadr + 3]) < 0.05:
            still += 5 * dt
            if still > 0.25:
                return True
        else:
            still = 0.0
    return bool(np.linalg.norm(data.qpos[adr:adr + 3] - data.site_xpos[site]) < 0.03)


def apply_contact(model, ball_solref=None, liner_solref=None, liner_prefix="cup_col"):
    """ball_solref: override the ball's contact (e.g. (-150000, -71) = stiff ball, same COR ~0.75).
    liner_solref: soft/damped catcher surface proxy - geoms whose name starts with liner_prefix get priority 1
    and this solref, so it (not the ball's) governs ball-catcher contacts."""
    if ball_solref is not None:
        model.geom_solref[model.geom("ball").id] = ball_solref
    if liner_solref is not None:
        for i in range(model.ngeom):
            if model.geom(i).name.startswith(liner_prefix):
                model.geom_priority[i] = 1
                model.geom_solref[i] = liner_solref


def evaluate(model, settings, throws, errs, mode="fast", return_trials=False):
    """settings: list of (tilt_deg, aim_mm, err_cm). Returns dict setting -> (caught, reachable, n)."""
    data = mujoco.MjData(model)
    cup_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("cup_col")}
    out, trials = {}, {}
    for si, (tilt, aim, err) in enumerate(settings):
        c = r = 0
        res = []
        for k, th in enumerate(throws):
            p, R = catcher_pose(th, tilt, aim / 1000)
            p = p + errs[k] * err / 100
            rng = np.random.default_rng(1000 * si + k)
            q, ep, er = ik6_restarts(model, data, p, R, rng)
            if ep > 0.005 or er > 5:
                res.append(-1); continue
            r += 1
            if mode == "fast":
                ok = fast_trial(model, data, th, q)
            else:
                ok, _ = full_trial(model, data, th, q, cup_geoms)
            c += int(ok); res.append(int(ok))
        out[(tilt, aim, err)] = (c, r, len(throws))
        trials[(tilt, aim, err)] = res
    return (out, trials) if return_trials else out


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="models/scene_v3.xml")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--tilt", type=float, nargs="*", default=[0, 20, 40])
    ap.add_argument("--aim", type=float, nargs="*", default=[0])
    ap.add_argument("--err", type=float, nargs="*", default=[0])
    ap.add_argument("--mode", default="fast")
    ap.add_argument("--ball_solref", type=float, nargs=2, default=None)
    ap.add_argument("--liner_solref", type=float, nargs=2, default=None)
    ap.add_argument("--liner_prefix", default="cup_col")
    a = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(str(ROOT / a.scene))
    apply_contact(model, a.ball_solref, a.liner_solref, a.liner_prefix)
    throws, errs = make_throws(a.n), aim_errors(a.n)
    settings = [(t, m, e) for t in a.tilt for m in a.aim for e in a.err]
    t = time.time()
    res = evaluate(model, settings, throws, errs, a.mode)
    for s, (c, r, n) in res.items():
        print(f"  tilt {s[0]:4.0f} aim {s[1]:+4.0f} err {s[2]:.1f}:  caught {c:2d}/{r} (n={n})")
    print(f"{a.scene} mode={a.mode} ball={a.ball_solref} liner={a.liner_solref}: {time.time()-t:.1f}s for {len(settings)*a.n} trials")
