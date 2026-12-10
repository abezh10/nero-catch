"""Score a catcher shape on the trained policy's REAL catching motions (co-design objective).

scripts/eval/record_catches.py saved, for ~2000 throws, the catcher mount's world pose every 10 ms and the ball state.
Here the recorded mount motion is replayed kinematically (a very heavy free body whose pose and velocity are
overwritten every physics step, so contacts see the true cup velocity) with the candidate shape's collision tiles
attached, and the ball is launched from its recorded state shortly before it reaches the catcher.
The ball gets the same drag / spin force and stiff contact as the training env; a catch is the env's rule
(within 3.5 cm of cup_center, < 0.4 m/s relative, for 0.5 s).

So the shape is scored on the policy's actual aim errors (anisotropic, timing), approach directions, catcher tilt
and cushioning motion, instead of a static IK pose + isotropic aim error.

align="center": the new shape is shifted along the mount axis so its cup_center sits where the recorded design's
cup_center was (a fine-tuned policy aims cup_center at the ball; the shift is a few cm at most).

    python design/legacy/replay_eval.py --scene models/scene_e2.xml            # sanity: should be close to recorded rate
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REC = ROOT / "runs" / "catch_records" / "e2_stereo_ft_s_60fps.npz"
STIFF = (-150000.0, -71.0)
HOLD_STEPS, HOLD_R, HOLD_V = 50, 0.035, 0.4
START_R = 0.30          # replay starts when the ball is this close to the catcher (well before contact)
WINDOW = 160            # control steps replayed at most (1.6 s; the 0.5 s hold must fit after the bounces)
CUP_MASS = 100.0
ITERS = (8, 10)          # solver iterations as in the MJX training env (catch/mjx_env.py)


def quat_slerp(q0, q1, t):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def quat_to_mat(q):
    m = np.zeros(9); mujoco.mju_quat2Mat(m, q); return m.reshape(3, 3)


def ang_vel(q0, q1, dt):
    """World-frame angular velocity taking q0 to q1 in dt."""
    dq = np.zeros(4); qi = np.zeros(4)
    mujoco.mju_negQuat(qi, q0); mujoco.mju_mulQuat(dq, q1, qi)
    if dq[0] < 0:
        dq = -dq
    v = np.zeros(3); mujoco.mju_quat2Vel(v, dq, dt)
    return v


def cup_geoms_from_scene(scene: Path):
    """Collision geoms of body 'cup' (in the cup body frame) + cup_center site, from a design's scene."""
    m = mujoco.MjModel.from_xml_path(str(scene))
    b = m.body("cup").id
    gs = []
    for i in range(m.ngeom):
        if m.geom_bodyid[i] != b or (m.geom_contype[i] == 0 and m.geom_conaffinity[i] == 0):
            continue
        if int(m.geom_type[i]) not in TYPES:
            raise ValueError(f"unsupported cup geom type {m.geom_type[i]} in {scene}")
        gs.append(dict(type=int(m.geom_type[i]), size=m.geom_size[i].copy(), pos=m.geom_pos[i].copy(),
                       quat=m.geom_quat[i].copy(), friction=m.geom_friction[i].copy(),
                       solref=m.geom_solref[i].copy(), solimp=m.geom_solimp[i].copy(), condim=int(m.geom_condim[i])))
    site = m.site_pos[m.site("cup_center").id].copy()
    if m.site_bodyid[m.site("cup_center").id] != b:
        raise ValueError("cup_center is not on body 'cup'")
    ball = m.geom("ball").id
    ballp = dict(friction=m.geom_friction[ball].copy(), solimp=m.geom_solimp[ball].copy(),
                 condim=int(m.geom_condim[ball]), radius=float(m.geom_size[ball][0]))
    return gs, site, ballp


def mount_transform(gs, site, tilt_deg=0.0, dx=0.0):
    """Tilt the bowl about the cup-frame y axis (pivot at the cup frame origin) and shift it along x.
    + tilt turns the opening (bowl +z) toward -x (the thrower side; the hood is on +x)."""
    if tilt_deg == 0.0 and dx == 0.0:
        return gs, site
    t = np.radians(tilt_deg)
    R = np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]])   # rotation about y by -t
    qR = np.zeros(4); mujoco.mju_mat2Quat(qR, R.ravel())
    off = np.array([dx, 0.0, 0.0])
    out = []
    for g in gs:
        g = dict(g)
        g["pos"] = R @ g["pos"] + off
        q = np.zeros(4); mujoco.mju_mulQuat(q, qR, g["quat"]); g["quat"] = q
        out.append(g)
    return out, R @ site + off


TYPES = {int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
         int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule", int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder"}
NSIZE = {"box": 3, "sphere": 1, "capsule": 2, "cylinder": 2}


def f(v):
    return " ".join(f"{x:.6g}" for x in np.ravel(v))


def build_replay_model(gs, site, ballp, shift=np.zeros(3)):
    geoms = []
    for k, g in enumerate(gs):
        t = TYPES[g["type"]]
        geoms.append(f'<geom name="cup_col{k}" type="{t}" size="{f(g["size"][:NSIZE[t]])}" pos="{f(g["pos"] + shift)}" '
                     f'quat="{f(g["quat"])}" friction="{f(g["friction"])}" solref="{f(g["solref"])}" '
                     f'solimp="{f(g["solimp"])}" condim="{g["condim"]}"/>')
    xml = f"""<mujoco>
  <option timestep="0.002" integrator="implicitfast" iterations="{ITERS[0]}" ls_iterations="{ITERS[1]}"/>
  <worldbody>
    <body name="cup"><freejoint name="cup"/>
      <inertial pos="0 0 0" mass="{CUP_MASS}" diaginertia="1 1 1"/>
      {chr(10).join(geoms)}
      <site name="cup_center" pos="{f(site + shift)}"/>
    </body>
    <body name="ball"><freejoint name="ball"/>
      <geom name="ball" type="sphere" size="{ballp['radius']:.6g}" mass="0.0577" friction="{f(ballp['friction'])}"
            solref="{STIFF[0]} {STIFF[1]}" solimp="{f(ballp['solimp'])}" condim="{ballp['condim']}"/>
    </body>
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


class Records:
    def __init__(self, path=REC, ref_site=None):
        r = np.load(path, allow_pickle=True)
        self.r = r
        self.dt = float(r["dt"])
        self.cup_p, self.cup_q, self.bp, self.bv = r["cup_p"], r["cup_q"], r["bp"], r["bv"]
        self.alive, self.caught = r["alive"], r["caught"]
        self.mass, self.cdrag, self.spin = r["mass"], r["cdrag"], r["spin"]
        self.sr = r["solref_d"] if "solref_d" in r.files else np.full(len(self.mass), STIFF[1])
        self.magnus = str(r["spin_model"]) == "magnus"
        self.n = len(self.mass)
        self.ref_site = ref_site       # recorded design's cup_center in the cup frame
        self.select()

    def centre(self, i, k, site):
        return self.cup_p[i, k] + quat_to_mat(self.cup_q[i, k]) @ site

    def select(self):
        """Start step per throw: first alive step with the ball within START_R of the recorded catcher, approaching.
        Throws that never get that close (tracking failures far from the catcher) can't be helped by the shape."""
        site = self.ref_site if self.ref_site is not None else np.array([0, 0, 0.0536])
        self.k0 = np.full(self.n, -1)
        for i in range(self.n):
            for k in range(self.bp.shape[1] - 1):
                if self.alive[i, k] < 0.5:
                    break
                d = self.bp[i, k] - self.centre(i, k, site)
                if np.linalg.norm(d) < START_R and d @ self.bv[i, k] < 0:
                    self.k0[i] = k
                    break
        self.usable = np.where(self.k0 >= 0)[0]


def replay_one(model, data, rec: Records, i, magnus=None):
    magnus = rec.magnus if magnus is None else magnus
    k0 = rec.k0[i]
    K = min(WINDOW, rec.cup_p.shape[1] - 1 - k0)
    n_sub = int(round(rec.dt / model.opt.timestep))
    cb = model.body("ball").id
    site = model.site("cup_center").id
    ball_geom = model.geom("ball").id
    model.geom_solref[ball_geom] = [STIFF[0], rec.sr[i]]
    model.body_mass[cb] = rec.mass[i]
    mujoco.mj_resetData(model, data)
    data.qpos[7:10] = rec.bp[i, k0]; data.qpos[10:14] = [1, 0, 0, 0]
    data.qvel[6:9] = rec.bv[i, k0]
    mb, cd, sp = rec.mass[i], rec.cdrag[i], rec.spin[i]
    hold = 0
    h = 1.0 / n_sub
    mujoco.mj_forward(model, data)
    c_prev = None
    for k in range(k0, k0 + K):
        p0, p1 = rec.cup_p[i, k], rec.cup_p[i, k + 1]
        q0, q1 = rec.cup_q[i, k], rec.cup_q[i, k + 1]
        v_lin = (p1 - p0) / rec.dt
        w = ang_vel(q0, q1, rec.dt)
        for s in range(n_sub):
            t = s * h
            data.qpos[0:3] = p0 + t * (p1 - p0)
            data.qpos[3:7] = quat_slerp(q0, q1, t)
            # freejoint angular velocity is in the body frame
            Rb = quat_to_mat(data.qpos[3:7])
            data.qvel[0:3] = v_lin; data.qvel[3:6] = Rb.T @ w
            v = data.qvel[6:9]
            fb = mb * (-cd * np.linalg.norm(v) * v + (np.cross(sp, v) if magnus else sp))
            data.xfrc_applied[cb, :3] = fb
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        c = data.site_xpos[site]
        bp = data.qpos[7:10]
        if np.linalg.norm(bp - c) > 0.6 and k > k0 + 10:
            return False
        cup_v = (c - c_prev) / rec.dt if c_prev is not None else v_lin     # cup_center velocity, like the env
        c_prev = c.copy()
        held = np.linalg.norm(bp - c) < HOLD_R and np.linalg.norm(data.qvel[6:9] - cup_v) < HOLD_V
        hold = hold + 1 if held else 0
        if hold >= HOLD_STEPS:
            return True
    return False


def score_scene(scene, rec: Records, idx=None, align="center"):
    """Catch rate over ALL recorded throws (unusable ones count as misses), plus over the usable subset."""
    gs, site, ballp = cup_geoms_from_scene(Path(scene))
    shift = np.zeros(3)
    if align == "center" and rec.ref_site is not None:
        shift = np.array([0.0, 0.0, rec.ref_site[2] - site[2]])
    model = build_replay_model(gs, site, ballp, shift)
    data = mujoco.MjData(model)
    idx = rec.usable if idx is None else idx
    ok = np.array([replay_one(model, data, rec, i) for i in idx])
    return float(ok.sum() / rec.n * len(rec.usable) / len(idx)), ok


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="models/scene_e2.xml")
    ap.add_argument("--rec", default=str(REC))
    ap.add_argument("--n", type=int, default=0, help="use the first n usable throws (0 = all)")
    ap.add_argument("--align", default="center")
    a = ap.parse_args()
    _, ref_site, _ = cup_geoms_from_scene(ROOT / "models/scene_e2.xml")
    rec = Records(Path(a.rec), ref_site=ref_site)
    idx = rec.usable[:a.n] if a.n else rec.usable
    t = time.time()
    s, ok = score_scene(ROOT / a.scene, rec, idx, a.align)
    rc = rec.caught[idx]
    print(f"{a.scene}: replay catch {s*100:.1f}% of all throws | usable {len(rec.usable)}/{rec.n} | "
          f"recorded catches in subset {rc.mean()*100:.1f}%, replay {ok.mean()*100:.1f}%, agreement {(ok == rc).mean()*100:.1f}% "
          f"| {time.time()-t:.0f}s for {len(idx)}")
