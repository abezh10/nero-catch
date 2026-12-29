"""Webcam-based catching env (MJX): the policy only sees the ball through simulated 1080p webcams (30 or 60 fps, --fps) and
a tracking filter, plus heavier domain randomization. Same 48-dim observation layout as CatchMJX, so a
policy trained there can be fine-tuned here.

Camera pipeline per frame (30 fps, generic 1080p USB webcam):
  true ball (at mid-exposure + rolling-shutter row time) -> pinhole projection with the TRUE camera
  -> detector output (u, v, apparent radius) with pixel noise, blur-dependent noise, radius bias,
     dropouts, outliers, occlusion near the catcher, out-of-frame
  -> arrives after the USB/processing latency
  -> EKF (ballistic + nominal drag) using the CALIBRATED camera (small pose/focal/latency errors),
     gated against outliers, re-initialised if it loses track
  -> policy observation: filter estimate predicted forward to the current time.
Depth comes from the ball's apparent size plus the known gravity curvature over several frames.

Domain randomization per throw: catcher + mounting hardware 120-130 g (catcher alone 112 g), ball mass/size/bounciness, joint servo gains and
damping, joint speed limit, 0-2 control steps of command latency, joint sensor noise, drag coefficient,
spin/wind side force.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.envs import base
from mujoco import mjx

from catch.mjx_env import G, Q_READY, RHO, CatchMJX
from catch import shape_field as SF
from catch import star_cup as SC

W_PX, H_PX, FPS = 1920.0, 1080.0, 30.0
H = 20                                       # true-state history (control steps) for delayed frames
CAM_POS = (-1.2, -0.6, 1.2)                  # nominal mount: behind-right of the arm base, 1.2 m high
CAM_AZ, CAM_EL = np.deg2rad(16.0), np.deg2rad(1.0)    # looking toward the thrower
CAM3_POS, CAM3_AZ, CAM3_EL = (1.2, -2.8, 1.0), np.deg2rad(90.0), np.deg2rad(8.0)   # optional side camera: looks across the flight path
CAM_ROLL = np.pi / 2                          # webcam on its side (portrait): 70 deg vertical view
HFOV = np.deg2rad(70.0)
BALL_R = 0.0335                              # radius the tracker assumes
V_MEAN = jp.array([-3.2, 0.0, 5.27])         # average release velocity (prior before the ball is seen)
P_MEAN = jp.array([4.0, 0.0, 0.95])
CD_NOM = 0.55
SIGMA_A = 0.8                                # tracker process noise (m/s^2): unmodelled drag/spin
SIG_PX_F, SIG_R_F = 3.0, 1.2                 # tracker's assumed detector noise (px), incl. residual calibration error
SIG_T = 0.003                                # tracker's assumed timestamp uncertainty (s) after an LED latency test
BALL_K, BALL_DAMP = 150000.0, 71.0              # "stiff" ball contact (MuJoCo direct solref): ~11 mm sink, COR ~0.75
CAM_KEYS = ("c_cpos", "c_cR", "c_cf", "c_bpos", "c_bR", "c_bf", "c_lat", "c_lat_b", "c_exp", "c_ro", "c_ro_b",
            "c_phase", "c_sig_c", "c_sig_r", "c_rbias", "c_pdrop", "c_pout")   # per-camera parameters
# Ball-detector error models (pick one with detector=...). Ranges are sampled per camera per throw and scaled by
# difficulty d and det. sig_c/sig_r: pixel noise of the centre/radius (px), plus blur_c/blur_r per px of motion blur;
# rbias: radius bias (px); pdrop: chance a clear view is missed; p_near_cup: detection chance within 8 cm of the cup;
# pout: chance a detection lands outlier_px (sd) away.
# "assumed": the original guesses. "synth_r3": the HSV detector measured on rendered frames of r3 throws
# (scripts/cameras/detector_errors.py -> runs/eval/detector_synth_r3.json, all 1926 frames; pdrop spans its size and
# blur bins). "net_synth_r3": the learned detector (trained on 1626 frames) on the held-out rooms
# (runs/eval/detector_synth_r3_net.json, 300 frames). It missed 1 of 249 clear views (pdrop spans its size bins) and
# made 1 outlier; pout is kept at a cautious 0.01 (measured 0.004).
DETECTOR_MODELS = {
    "assumed": dict(sig_c=(0.3, 1.5), sig_r=(0.3, 1.0), blur_c=0.15, blur_r=0.10, rbias=(-0.6, 0.6),
                    pdrop=(0.02, 0.15), p_near_cup=0.3, pout=0.01, outlier_px=80.0),
    "synth_r3": dict(sig_c=(0.515, 1.358), sig_r=(0.79, 0.79), blur_c=0.142, blur_r=0.131, rbias=(-1.956, 0.294),
                     pdrop=(0.165, 0.227), p_near_cup=0.514, pout=0.144, outlier_px=80.0),
    "net_synth_r3": dict(sig_c=(0.429, 0.696), sig_r=(0.502, 0.502), blur_c=0.081, blur_r=0.0, rbias=(-0.335, 0.326),
                         pdrop=(0.0, 0.022), p_near_cup=0.083, pout=0.01, outlier_px=80.0),
}


def look_rot(az, el, roll):
    """Camera-to-world rotation; camera axes x right, y down, z forward (OpenCV)."""
    f = jp.array([jp.cos(el) * jp.cos(az), jp.cos(el) * jp.sin(az), jp.sin(el)])
    r = jp.cross(f, jp.array([0.0, 0.0, 1.0])); r = r / jp.linalg.norm(r)
    d = jp.cross(f, r)
    cr, sr = jp.cos(roll), jp.sin(roll)
    return jp.stack([cr * r + sr * d, -sr * r + cr * d, f], axis=1)


def project(p, pos, R, f, radius):
    pc = R.T @ (p - pos)
    zc = jp.maximum(pc[2], 1e-3)
    return jp.array([W_PX / 2 + f * pc[0] / zc, H_PX / 2 + f * pc[1] / zc, f * radius / zc]), pc[2]


# Real-arm model fitted from rig/arm/logs/20261121_235032_L1 (move_js streaming at 100 Hz, catcher cup 110 g):
# every joint behaves like a ~70 ms first-order filter on the commanded target followed by a stiff servo.
FIT_KP = [640.0, 640.0, 240.0, 480.0, 240.0, 80.0, 80.0]
FIT_KV = [-3.95, -7.02, -1.63, -4.96, -0.56, -0.51, -0.49]     # MuJoCo biasprm[2] convention (negative)
FIT_TAU = [0.070, 0.070, 0.070, 0.070, 0.085, 0.070, 0.070]   # s


def _drag(v, c):
    return G - c * jp.linalg.norm(v) * v


def ballistic(x, dt, c, n=4, magnus=False):
    """Propagate the tracker state. 6-state x = (p, v). 9-state x = (p, v, e) with either
    e = a constant extra acceleration (the spin push, magnus=False), or
    e = s, a spin vector (1/s) giving the Magnus acceleration s x v, which turns with the ball's velocity (magnus=True)."""
    p, v = x[:3], x[3:6]
    e = x[6:9] if x.shape[0] == 9 else jp.zeros(3)
    h = dt / n
    for _ in range(n):
        a = _drag(v, c) + (jp.cross(e, v) if magnus else e)
        p = p + v * h + 0.5 * a * h * h
        v = v + a * h
    return jp.concatenate([p, v, x[6:]])


SIGMA_A_SPIN = 2.0      # 9-state trackers: remaining unmodelled acceleration once spin is a state, m/s^2 (tuned: tracker_bench 60 fps)
SIGMA_AW = 0.4          # 9-state tracker: how fast the spin push may drift (random walk), m/s^2 per sqrt(s)
A_SIDE_PRIOR = 0.35     # 9-state tracker: prior std of the spin push per axis, m/s^2
SPIN_S = 0.06           # "magnus" spin physics: std of the spin vector s per axis (1/s); |s x v| ~ 0.5 m/s^2 at 6 m/s
SIGMA_SW = 0.02         # magnus tracker: spin-vector random walk, 1/s per sqrt(s)
S_PRIOR = 0.03          # magnus tracker: prior std of the spin vector per axis, 1/s (tuned)


NG, T_GRID = 64, 1.6     # meeting-point search: path sampled at NG times over T_GRID s (as CatchMJX._predict)


def flight_path(p, v, e, c_drag, magnus, n=NG, T=T_GRID):
    """Ball flight from (p, v) with quadratic drag c_drag and spin e (magnus: spin vector, push e x v; else a constant
    push e): positions, velocities and accelerations at n times over T s, t = 0 included (4 substeps per interval)."""
    h = T / (n - 1) / 4
    acc = lambda vv: G - c_drag * jp.linalg.norm(vv) * vv + (jp.cross(e, vv) if magnus else e)

    def step(carry, _):
        pp, vv = carry
        for _ in range(4):
            a = acc(vv); pp = pp + vv * h + 0.5 * a * h * h; vv = vv + a * h
        return (pp, vv), (pp, vv)
    _, (P, V) = jax.lax.scan(step, (p, v), None, length=n - 1)
    P, V = jp.concatenate([p[None], P]), jp.concatenate([v[None], V])
    return P, V, jax.vmap(acc)(V)


def closest(P, V, A, c, valid=None):
    """Closest approach of a sampled path (flight_path, t = 0 at its first sample) to point c, refined between samples
    by one Newton step on the distance: -> point, time, velocity there, distance."""
    h = T_GRID / (P.shape[0] - 1)
    d = jp.linalg.norm(P - c, axis=1)
    if valid is not None:
        d = jp.where(valid, d, jp.inf)
    i = jp.argmin(d)
    r, v, a = P[i] - c, V[i], A[i]
    dt = jp.clip(-(r @ v) / (v @ v + r @ a + 1e-6), -h, h)
    dt = jp.where(i == 0, jp.maximum(dt, 0.0), dt)
    Pc = P[i] + v * dt + 0.5 * a * dt * dt
    return Pc, i * h + dt, v + a * dt, jp.linalg.norm(Pc - c)


def ekf_predict(x, P, dt, c, magnus=False):
    n = x.shape[0]
    if n == 9 and magnus:                       # nonlinear (s x v): linearise the propagation numerically
        F = jax.jacfwd(lambda xx: ballistic(xx, dt, c, magnus=True))(x)
    else:
        F = jp.eye(n).at[:3, 3:6].set(jp.eye(3) * dt)
        if n == 9:
            F = F.at[:3, 6:9].set(jp.eye(3) * dt ** 2 / 2).at[3:6, 6:9].set(jp.eye(3) * dt)
    q = SIGMA_A_SPIN ** 2 if n == 9 else SIGMA_A ** 2
    Q = jp.zeros((n, n)).at[:6, :6].set(jp.kron(jp.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]), jp.eye(3)) * q)
    if n == 9:
        Q = Q.at[6:9, 6:9].set(jp.eye(3) * (SIGMA_SW if magnus else SIGMA_AW) ** 2 * dt)
    return ballistic(x, dt, c, magnus=magnus), F @ P @ F.T + Q


class CatchCamMJX(CatchMJX):
    def __init__(self, catcher: str = "v2t", mass_range=None, cam_pos=CAM_POS,
                 cam_az=CAM_AZ, cam_el=CAM_EL, cam_roll=CAM_ROLL, randomize: bool = True,
                 difficulty: str = "full", obs_lag: float = 0.0, incup_latch: bool = False, n_cams: int = 1,
                 arm: str = "fit", obs: str = "v1", sense: str = "cam", dpow: float = 1.0, priv: bool = False, contact: str = "soft",
                 tracker: str = "ekf6", spin_model: str = "const", fps: float = FPS,
                 shape_amp: float = 0.0, shape_zero_frac: float = 0.2, shape_coef=None,
                 star_code=None, star_spread: float = 0.25, star_g_per_cm3: float = 1.0058, star_center=None, star_smooth: bool = False, star_family: str = "radial", star_print: str = None, cushion: float = 0.0, cushion_mode: str = "match", calib: float = 1.0, det: float = 1.0, detector: str = "assumed", hold_r: float = 0.035,
                 reward: str = "v1", aim: str = "shortcut", effort: float = 0.0, rot_effort: float = 0.0,
                 still: float = 0.0, effort_ramp: float = 0.0, control: str = "policy", residual_scale: float = 0.0,
                 residual_penalty: float = 0.0, live_gaps: bool = False, act_tau: float = 0.0,
                 joint_vel_cost: float = 0.0005, ready_pose: str = "", ball_damp=None, **kw):
        super().__init__(catcher, randomize=True, **kw)
        # reward "v1": intercept/align shaping against the true ball's drag-free path (CatchMJX._predict), which misses
        # where the ball really arrives by ~15 cm 1 s out; "v2": against the true path with drag and spin, fixed at reset.
        self.reward_ver = reward
        # aim "shortcut": first-order drag compensation (balls arrive ~0.3 m above the target box); "exact": shooting.
        self.aim = aim
        # motion costs per step: effort per metre the cup moves (the plain distance, so one steady move is cheapest),
        # rot_effort per radian its axis turns, still per (m/s)^2 of cup speed once the ball has been held 10 steps;
        # all scaled by a ramp from 0 to 1 over effort_ramp env steps (per env, counted across episodes)
        self.effort, self.rot_effort, self.still, self.effort_ramp = effort, rot_effort, still, effort_ramp
        # live_gaps: what the real loop does that sim hid. A 0-1 s wait before release (the thrower holds the ball, out
        # of sight); a tracker start that doesn't know the release time; no ball inputs before the first detection;
        # 5% of throws never seen (paid for holding the ready pose) and 3% lost mid-flight; control periods of 8, 10
        # or 12 ms; joint feedback (and the cup pose from it) one step old; command delay 0-3 steps instead of 0-2.
        # Episodes get 100 more steps for the wait.
        self.live_gaps = bool(live_gaps)
        self.episode_steps = 360 if self.live_gaps else 260
        assert not (self.live_gaps and obs == "v1"), "live_gaps needs obs v2 or v3 (v1 shows the time since release)"
        # act_tau: first-order low-pass (time constant in s, 0 = off) on the velocity command before it moves the joint
        # targets, on top of the arm controller's own smoothing (c_tau). The live loop must apply the same filter.
        self.act_tau = float(act_tau)
        # ball contact damping per throw: None = nominal +-20%; (lo, hi) = log-uniform between these multiples of the
        # nominal (stiff contact: 0.46-1.92 x 71 gives drop-test COR 0.85-0.65, scripts/physics/bounce_cal.py --stiff)
        self.ball_damp = None if ball_damp is None else tuple(float(x) for x in np.log(np.asarray(ball_damp, float)))
        # joint_vel_cost: per (rad/s)^2 of joint speed, summed over the 7 joints, every step. Joint swings that cancel
        # at the cup cost nothing in effort/rot_effort but show up here.
        self.joint_vel_cost = float(joint_vel_cost)
        # ready_pose: JSON file whose "q" is the pose each throw starts (and a never-seen throw waits) in; "" = Q_READY
        self.q_ready = jp.array(json.loads(Path(ready_pose).read_text())["q"]) if ready_pose else Q_READY
        if mass_range is None:   # catcher + mounting hardware, per design (v3: printed part 120 g + bolts)
            mass_range = {"v3": (0.128, 0.140), "r1": (0.115, 0.140), "h1": (0.140, 0.165), "h1c": (0.140, 0.165), "e2": (0.120, 0.165)}.get(catcher, (0.120, 0.130))   # r1: est. 119 g + 8 g, +-10%; h1/h1c: hood optimizer winner hoodB_2, est. 142 g + 10 g, +-8% (h1c = same part, 12x16 collision grid, ~2x faster MJX); e2: round-2 rigid winner rigidE2_2, 119 g calibrated / ~150 g solid print + 8 g
        m = self.mj_model
        self.cup_body = int(m.body("cup").id)
        self.ball_geom = int(m.geom("ball").id)
        self.m_cup0 = float(m.body_mass[self.cup_body])
        self.I_cup0 = jp.array(m.body_inertia[self.cup_body])
        self.fps = float(fps)     # camera frame rate (both cameras)
        # Shape-conditioned training: each throw gets its own catcher shape = this catcher + a random radial
        # displacement field (catch/shape_field.py, 8 x 6 B-spline coefficients ~ N(0, shape_amp mm); a fraction
        # shape_zero_frac keep the base shape). The policy sees the coefficients / shape_amp. shape_coef (8 x 6 mm)
        # fixes one shape for every throw (evaluation of a design).
        self.shape_amp = float(shape_amp)
        self.shape_zero_frac = float(shape_zero_frac)
        self.shape_coef = None if shape_coef is None else jp.asarray(shape_coef, jp.float32)
        if self.shape_amp > 0 or self.shape_coef is not None:
            ids, sp, sq, ss = SF.base_tiles(self.mj_model, int(self.mj_model.body("cup").id))
            self.sh_ids = jp.array(ids); self.sh_pos, self.sh_quat, self.sh_size = jp.array(sp), jp.array(sq), jp.array(ss)
        self.shape_on = self.shape_amp > 0 or self.shape_coef is not None
        # From-scratch "star cup" family (catch/star_cup.py, catcher "star"): every throw gets its own design
        # (57-number code, random prior unless star_code fixes one design); the policy sees the code.
        self.star = catcher in ("star", "star_rib")
        self.star_rib = catcher == "star_rib"     # + internal ribs (69-number code)
        # loft family (68-number code: rings that lean, free ring heights): star_family "loft" or a 68-number design;
        # 57-number designs given to a loft env become the same cup as a loft code (SC.to_loft)
        self.star_loft = self.star and (star_family == "loft" or any(
            c is not None and len(c) == SC.N_CODE_LOFT for c in (star_code, star_center)))
        if self.star:
            ids, _, _, _ = SF.base_tiles(self.mj_model, int(self.mj_model.body("cup").id))
            assert len(ids) == SC.n_tiles(self.star_rib), len(ids)
            self.st_ids = jp.array(ids)
            self.st_floor = int(self.mj_model.geom("cup_col_floor").id)
            self.st_site = int(self.mj_model.site("cup_center").id)
            def pad(c):
                if c is None:
                    return None
                if self.star_loft:
                    return jp.asarray(c if len(c) == SC.N_CODE_LOFT else SC.to_loft(c), jp.float32)
                return jp.asarray(SC.pad_code(c, self.star_rib), jp.float32)
            self.star_code = pad(star_code)
            self.star_spread, self.star_gpc = float(star_spread), float(star_g_per_cm3)
            self.star_print = star_print or None    # cup mass: None = the original model, "normal" / "thin" = printed
            self.star_smooth = bool(star_smooth)   # prior: smooth designs (noise around the centre, then smoothed)
            self.star_center = pad(star_center) if self.star else (None if star_center is None else jp.asarray(star_center, jp.float32))
        self.tracker = tracker    # "ekf6": position + velocity; "spin": + the spin push estimated from the path's curve
        self.nx = 9 if tracker in ("spin", "magnus") else 6
        self.mag = tracker == "magnus"
        self.spin_model = spin_model   # ball physics: "const" = constant side push; "magnus" = s x v (turns with the ball)
        self.dpow = dpow    # mixed difficulty: d = U**dpow (< 1 skews training toward realistic throws)
        self.cushion_mode = cushion_mode   # "match" (v1, Gaussian) or "give" (give-and-cradle)
        self.cushion = float(cushion)  # reward for matching the ball's velocity while it is at/in the cup (soft catch)
        self.det = float(det)       # scale on ball-detector errors (pixel noise, size bias, dropouts, outliers)
        self.det_model = DETECTOR_MODELS[detector]   # which measured or assumed error model det scales
        # control "policy": the action moves the joint targets; "planner": catch/catch_planner.py picks the catch pose
        # and moves there, and the action adds residual_scale * action on top (0 = the planner alone), costing
        # residual_penalty * |residual|^2 per step; the policy also sees the plan (19 inputs at the very end)
        self.control, self.residual_scale, self.residual_penalty = control, float(residual_scale), float(residual_penalty)
        if control == "planner":
            from catch import catch_planner
            from catch.arm_kinematics import ArmKinematics
            self.planner, self.kin = catch_planner, ArmKinematics(self.mj_model)
        self.calib = float(calib)   # scale on camera calibration errors (pose/focal/timing); 1 = checkerboard + arm-target
        self.hold_r = float(hold_r)  # non-star catchers: held = ball within hold_r of cup_center (+ moving with it)
        self.sense = sense  # "cam" = tracker estimate (real); "perfect" = true ball state (ceiling analysis only)
        self.priv = priv    # True: obs = {"state": policy obs, "privileged_state": policy obs + true state for the critic}
        self.obs_ver = obs  # "v1": original 48-dim layout; "v2": no release time, + tracker lock/uncertainty, action history;
                            # "v3": v2 with the meeting point from the tracker's own path model (drag + spin, refined
                            # between samples) + meeting-point uncertainty and tracker health (6 inputs, at the very end)
        self.arm = arm      # "fit": measured real-arm response (command filter + stiff servo); "legacy": old guess
        if arm == "fit":
            self.kp0, self.kv0, self.tau0 = jp.array(FIT_KP), jp.array(FIT_KV), jp.array(FIT_TAU)
        else:
            self.kp0 = jp.array(m.actuator_gainprm[:7, 0])
            self.kv0 = jp.array(m.actuator_biasprm[:7, 2])
            self.tau0 = jp.zeros(7)
        # Ball contact. "soft" (the model's -20000 -28) lets a 6.7 m/s ball sink ~40 mm, more than its radius, so it
        # passes through thin catcher walls (found 2026-11-23). "stiff": same COR (~0.75), ~11 mm sink, like a real ball.
        self.contact = contact
        if contact == "stiff":
            m.geom_solref[self.ball_geom] = [-BALL_K, -BALL_DAMP]
            self.mx = mjx.put_model(m)
        self.sr0 = float(m.geom_solref[self.ball_geom, 1])
        self.mass_range = mass_range
        self.cam_pos0 = jp.array(cam_pos)
        self.cam_az0, self.cam_el0, self.cam_roll0 = float(cam_az), float(cam_el), float(cam_roll)
        # camera mounts (pos, az, el, roll). Second webcam mirrors the first across the throw line (1.2 m baseline).
        self.cams = [(tuple(cam_pos), float(cam_az), float(cam_el), float(cam_roll))]
        if n_cams >= 2:
            self.cams.append(((cam_pos[0], -cam_pos[1], cam_pos[2]), -float(cam_az), float(cam_el), float(cam_roll)))
        if n_cams >= 3:   # side view: sees depth along the throw, the stereo pair's weakest direction
            self.cams.append((CAM3_POS, float(CAM3_AZ), float(CAM3_EL), float(cam_roll)))
        self.n_cams = len(self.cams)
        self.dr = randomize
        # "full": every throw at realistic difficulty. "mixed": each throw draws a difficulty d in [0, 1] that
        # scales all randomization/noise (0 = ideal camera + nominal arm, 1 = full realism); for training.
        self.mixed = difficulty == "mixed"
        self.obs_lag = obs_lag            # show the tracker estimate this many seconds old (matches base-env semantics)
        self.incup_latch = incup_latch    # once the tracked ball enters the catcher, report it AT the catcher
                                          # until the camera sees it leave (it is hidden inside the catcher)
        self.fixed_d = None if difficulty in ("full", "mixed") else float(difficulty)   # e.g. "0.0" for analysis
        self.c_nom = 0.5 * RHO * CD_NOM * jp.pi * BALL_R ** 2 / 0.0577

    # ------------------------------------------------------------------ per-throw physics model
    def _model(self, info):
        mx = self.mx
        mc, mb = info["c_mc"], info["c_mb"]
        kp, kv = self.kp0 * info["c_kp"], self.kv0 * info["c_kv"]
        if self.star:
            ids, sz = self.st_ids, info["c_gsize"]
            fl = self.st_floor
            mx = mx.replace(geom_pos=mx.geom_pos.at[ids].set(info["c_gpos"]),
                            geom_quat=mx.geom_quat.at[ids].set(info["c_gquat"]),
                            geom_size=mx.geom_size.at[ids].set(sz).at[fl, :2].set(info["c_fsize"][:2]),
                            geom_rbound=mx.geom_rbound.at[ids].set(jp.linalg.norm(sz, axis=-1)).at[fl].set(
                                jp.linalg.norm(info["c_fsize"][:2])),
                            site_pos=mx.site_pos.at[self.st_site].set(info["c_rest"]))
            if hasattr(mx, "geom_aabb"):
                mx = mx.replace(geom_aabb=mx.geom_aabb.at[ids, 3:].set(sz).at[fl, 3:].set(
                    jp.array([info["c_fsize"][0], info["c_fsize"][0], info["c_fsize"][1]])))
        if self.shape_on:
            ids = self.sh_ids
            sz = info["c_gsize"]
            mx = mx.replace(geom_pos=mx.geom_pos.at[ids].set(info["c_gpos"]),
                            geom_quat=mx.geom_quat.at[ids].set(info["c_gquat"]),
                            geom_size=mx.geom_size.at[ids].set(sz),
                            geom_rbound=mx.geom_rbound.at[ids].set(jp.linalg.norm(sz, axis=-1)))
            if hasattr(mx, "geom_aabb"):
                mx = mx.replace(geom_aabb=mx.geom_aabb.at[ids, 3:].set(sz))
        return mx.replace(
            body_mass=mx.body_mass.at[self.cup_body].set(mc).at[self.ball_body].set(mb),
            body_inertia=mx.body_inertia.at[self.cup_body].set(self.I_cup0 * mc / self.m_cup0),
            actuator_gainprm=mx.actuator_gainprm.at[:7, 0].set(kp),
            actuator_biasprm=mx.actuator_biasprm.at[:7, 1].set(-kp).at[:7, 2].set(kv),
            dof_damping=mx.dof_damping.at[:7].set(info["c_dd"]),
            geom_solref=mx.geom_solref.at[self.ball_geom, 1].set(info["c_sr"]))

    # ------------------------------------------------------------------ camera + tracker
    def _ball_now(self, info, t):
        """Tracker estimate predicted forward to time t."""
        x = ballistic(info["c_x"], t - info["c_tx"], self.c_nom, magnus=self.mag)
        return x[:3], x[3:6]

    def _a_side(self, info):
        """Tracker's estimate of the spin push now (zero for the 6-state tracker)."""
        if self.nx == 6:
            return jp.zeros(3)
        if self.mag:
            return jp.cross(info["c_x"][6:9], info["c_x"][3:6])
        return info["c_x"][6:9]

    def _predict_acc(self, p, v, c, acc):
        """Like _predict, with a constant acceleration acc instead of gravity (gravity + estimated spin push)."""
        ts = jp.linspace(0.0, 1.6, 64)
        P = p[None] + v[None] * ts[:, None] + 0.5 * acc[None] * ts[:, None] ** 2
        d = jp.linalg.norm(P - c[None], axis=1)
        i = jp.argmin(d)
        return P[i], ts[i], v + acc * ts[i], d[i]

    def _camera(self, info, t_now, cup_c):
        info = dict(info)
        keys = jax.random.split(info["c_cam_key"], self.n_cams + 1)
        info["c_cam_key"] = keys[0]
        any_vis = jp.array(False)
        dbg = info["c_dbg"]
        info["c_away"] = jp.array(False)
        for i in range(self.n_cams):
            cam = {k: info[k][i] for k in CAM_KEYS}
            info, vis_i, dbg_i = self._camera_one(info, cam, i, keys[i + 1], t_now, cup_c)
            any_vis = any_vis | vis_i
            dbg = jp.where(vis_i, dbg_i, dbg)
        info["c_dbg"] = dbg.at[0].set(any_vis.astype(jp.float32))
        return info

    def _camera_one(self, info, cam, i, key, t_now, cup_c):
        k = jax.random.split(key, 8)
        last_n = info["c_last_n"][i]
        n = jp.floor((t_now - cam["c_lat"] - cam["c_phase"]) * self.fps).astype(jp.int32)
        new = (n >= 0) & (n > last_n)
        t_c = cam["c_phase"] + n.astype(jp.float32) / self.fps

        def true_at(t):
            if self.live_gaps:   # control periods vary: the newest row at or before t, by its time stamp
                r = jp.clip(jp.sum(info["c_hist"][:, 6] <= t + 1e-6) - 1, 0, H - 1)
                s = info["c_hist"][r]
                tau = t - jp.maximum(s[6], info["c_trel"])   # a row from before release: the ball leaves p0 at c_trel
            else:
                j = jp.clip(jp.ceil((t_now - t) / self.ctrl_dt - 1e-4), 0, H - 1).astype(jp.int32)
                s = info["c_hist"][H - 1 - j]
                tau = t - (t_now - j * self.ctrl_dt)
            return s[:3] + s[3:6] * tau + 0.5 * G * tau ** 2, s[3:6] + G * tau

        cam_t = (cam["c_cpos"], cam["c_cR"], cam["c_cf"])
        t0 = t_c + cam["c_exp"] / 2
        p, _ = true_at(t0)
        uvr, _ = project(p, *cam_t, info["c_rball"])
        t1 = t0 + jp.clip(uvr[1] / H_PX, 0, 1) * cam["c_ro"]   # rolling shutter: lower rows later
        p, v = true_at(t1)
        uvr, zc = project(p, *cam_t, info["c_rball"])
        uvr2, _ = project(p + v * 1e-3, *cam_t, info["c_rball"])
        blur = jp.linalg.norm(uvr2[:2] - uvr[:2]) * 1e3 * cam["c_exp"]       # motion-blur streak, px
        m = self.det_model
        sc = cam["c_sig_c"] + m["blur_c"] * blur
        sr = cam["c_sig_r"] + m["blur_r"] * blur
        noise = jax.random.normal(k[1], (3,)) * jp.array([sc, sc, sr])
        meas = uvr + noise + jp.array([0.0, 0.0, cam["c_rbias"]])
        outlier = jax.random.uniform(k[2]) < cam["c_pout"]
        meas = jp.where(outlier, meas + jp.concatenate([jax.random.normal(k[3], (2,)) * m["outlier_px"], jp.zeros(1)]), meas)
        near_cup = jp.linalg.norm(p - cup_c) < 0.08
        p_det = jp.where(near_cup, m["p_near_cup"], 1.0 - cam["c_pdrop"])
        visible = (new & (zc > 0.2) & (meas[0] > 0) & (meas[0] < W_PX) & (meas[1] > 0) & (meas[1] < H_PX)
                   & (meas[2] > 2.0) & (jax.random.uniform(k[4]) < p_det))
        if self.live_gaps:   # in the thrower's hand until release; never seen; lost from some time on
            visible = visible & (t1 >= info["c_trel"]) & ~info["c_blind"] & (t1 < info["c_tlost"])
        info["c_last_n"] = info["c_last_n"].at[i].set(jp.where(new, n, last_n))

        # ---- tracker (only knows the calibrated camera and its own clock)
        cam_b = (cam["c_bpos"], cam["c_bR"], cam["c_bf"])
        t_hat = t_c + (cam["c_lat"] - cam["c_lat_b"]) + cam["c_exp"] / 2 + meas[1] / H_PX * cam["c_ro_b"]
        x, P, tx = info["c_x"], info["c_P"], info["c_tx"]
        # frames from a slower camera can arrive after newer frames from the other one (out of sequence):
        # keep the filter at the newest time and compare the frame against the state propagated BACK to its time
        t_new = jp.maximum(t_hat, tx)
        h = lambda xx: project(ballistic(xx, t_hat - t_new, self.c_nom, magnus=self.mag)[:3], *cam_b, BALL_R)[0]
        xp, Pp = ekf_predict(x, P, t_new - tx, self.c_nom, magnus=self.mag)
        # expected motion blur from the tracker's own prediction -> inflate the detector noise it assumes
        # ... and for timestamp uncertainty: a fast-moving ball in the image turns a few ms into many pixels
        speed_b = jp.linalg.norm(h(ballistic(xp, 1e-3, self.c_nom, magnus=self.mag))[:2] - h(xp)[:2]) * 1e3   # px/s
        blur_b = speed_b * cam["c_exp"]
        sp_f = jp.sqrt((SIG_PX_F + 0.15 * blur_b) ** 2 + (speed_b * SIG_T) ** 2)
        sr_f = SIG_R_F + 0.10 * blur_b
        Rn = jp.diag(jp.array([sp_f ** 2, sp_f ** 2, sr_f ** 2]))
        Hm = jax.jacfwd(h)(xp)
        S = Hm @ Pp @ Hm.T + Rn
        Si = jp.linalg.inv(S)
        y = meas - h(xp)
        nis = y @ Si @ y
        K = Pp @ Hm.T @ Si
        IKH = jp.eye(self.nx) - K @ Hm
        xu = xp + K @ y
        Pu = IKH @ Pp @ IKH.T + K @ Rn @ K.T
        Pu = 0.5 * (Pu + Pu.T)
        accept = nis < 21.1          # chi-square 3 dof, 99.99%

        # (re)initialise from one detection: back-project with depth from apparent size
        z = cam_b[2] * BALL_R / jp.maximum(meas[2], 2.0)
        pc = jp.array([(meas[0] - W_PX / 2) * z / cam_b[2], (meas[1] - H_PX / 2) * z / cam_b[2], z])
        p_init = cam_b[0] + cam_b[1] @ pc
        v_init = V_MEAN if self.live_gaps else V_MEAN + G * t_hat   # live gaps: the tracker doesn't know the release time
        sp = z * SIG_PX_F / cam_b[2]
        Pc = jp.diag(jp.array([sp ** 2, sp ** 2, (z * SIG_R_F / jp.maximum(meas[2], 2.0)) ** 2]))
        P_init = jp.zeros((self.nx, self.nx)).at[:3, :3].set(cam_b[1] @ Pc @ cam_b[1].T).at[3:6, 3:6].set(
            jp.diag(jp.array([1.5, 0.8, 2.0]) ** 2))
        x_init = jp.concatenate([p_init, v_init])
        if self.nx == 9:
            P_init = P_init.at[6:9, 6:9].set(jp.eye(3) * (S_PRIOR if self.mag else A_SIDE_PRIOR) ** 2)
            x_init = jp.concatenate([x_init, jp.zeros(3)])

        # is this detection clearly outside the catcher? (catcher position is known from the arm's kinematics)
        uvr_cup, z_cup = project(cup_c, *cam_b, BALL_R)
        away = visible & (jp.linalg.norm(meas[:2] - uvr_cup[:2]) * jp.maximum(z_cup, 0.2) / cam_b[2] > 0.10)
        incup = info["c_incup"] if self.incup_latch else jp.array(False)
        # in the catcher: the ball is hidden/bouncing, so pause the tracker; restart once it is seen outside
        do_init = visible & ((~info["c_init"]) | (info["c_nrej"] >= 4) | (incup & away))
        do_upd = visible & info["c_init"] & (info["c_nrej"] < 4) & ~incup
        sel = lambda a, b, c: jp.where(do_init, a, jp.where(do_upd, b, c))
        info["c_x"] = sel(x_init, jp.where(accept, xu, xp), x)
        info["c_P"] = sel(P_init, jp.where(accept, Pu, Pp), P)
        info["c_tx"] = sel(t_hat, t_new, tx)
        info["c_nrej"] = jp.where(do_init, 0, jp.where(do_upd, jp.where(accept, 0, info["c_nrej"] + 1), info["c_nrej"]))
        info["c_tinit"] = jp.where(do_init & ~info["c_init"], t_hat, info["c_tinit"])
        info["c_init"] = info["c_init"] | do_init
        dbg = jp.concatenate([jp.array([visible, nis, accept, do_init, new], jp.float32), meas, uvr])
        info["c_away"] = info["c_away"] | away
        return info, visible, dbg

    # ------------------------------------------------------------------ observation
    def _obs(self, data, info):
        o, extra = self._obs_policy(data, info)
        if self.star:
            o = jp.concatenate([o, SC.code_obs(info["c_star"])])
        if self.shape_on:      # shape code for the policy (unit scale)
            o = jp.concatenate([o, jp.ravel(info["c_ffd"]) / max(self.shape_amp, 1.0)])
        if self.obs_ver == "v3":   # last, so a v2 checkpoint extends to v3 by appending zero weights
            o = jp.concatenate([o, extra])
        if self.control == "planner":   # the plan: goal pose and catch point from here, time to the catch, last command
            on = info["c_plan_on"].astype(jp.float32)
            o = jp.concatenate([o, (info["c_plan_q"] - data.qpos[:7]) * on,
                                jp.array([jp.clip(info["c_plan_t"] - data.time, 0.0, 2.0) * on]),
                                (info["c_plan_p"] - self._cup(data)[0]) * on * 10, info["c_plan_a"],
                                jp.array([info["c_plan_new"].astype(jp.float32)])])
        o = jp.where(jp.isfinite(o), o, 0.0)
        if not self.priv:
            return o
        p = jp.concatenate([o, self._priv_extra(data, info)])
        return {"state": o, "privileged_state": jp.where(jp.isfinite(p), p, 0.0)}

    def _priv_extra(self, data, info):
        """True state + this throw's randomization, for the critic only (asymmetric actor-critic).
        Roughly unit-scaled; train_mjx also sets the normalizer stats for these from a rollout."""
        bp = data.qpos[self.adr:self.adr + 3]; bv = data.qvel[self.vadr:self.vadr + 3]
        c, z, x = self._cup(data)
        P, t, vP, miss = self._predict(bp, bv, c)
        ep, ev = self._ball_now(info, data.time - self.obs_lag)
        cup_v = info["c_cupv"]
        dist = jp.linalg.norm(bp - c)
        f = lambda v: jp.ravel(jp.asarray(v, jp.float32))
        return jp.concatenate([
            f(bp - c), f(bv * 0.2), f(bp), f(P - c), f(t), f(vP * 0.2), f(miss),        # true ball + true prediction
            f((ep - bp) * 10), f(ev - bv) * 0.5, f(info["c_init"]),                    # tracker error
            f(dist), f(jp.linalg.norm(bv - cup_v) * 0.2), f(info["c_hold"] / 50.0), f(info["c_incup"]), f(info["c_reached"]),
            f(data.time), f(info["c_T"]), f(data.qvel[:7] * 0.2),
            f(info["c_diff"]), f((info["c_mc"] - 0.13) * 50), f((info["c_mb"] - 0.0577) * 300),
            f((info["c_kp"] - 1) * 4), f((info["c_kv"] - 1) * 3), f((info["c_tau"] / self.tau0.clip(1e-3) - 1) * 5),
            f(info["c_dd"] * 5), f(info["c_sr"] / self.sr0 - 1) * 5, f(info["c_vscale"]), f(info["c_adelay"]),
            f(info["c_spin"]), f(info["c_cdrag"] * 100), f((info["c_rball"] - 0.0335) * 1000),
            f(info["c_lat"] * 20), f((info["c_lat_b"] - info["c_lat"]) * 300), f((info["c_bf"] / info["c_cf"] - 1) * 200),
            f((info["c_bpos"] - info["c_cpos"]) * 100), f(info["c_sig_c"]), f(info["c_rbias"]), f(info["c_pdrop"] * 10)])

    def _obs_policy(self, data, info):
        bp, bv = self._ball_now(info, data.time - self.obs_lag)
        c, z, x = self._cup(data)
        q_fb, qd_fb = data.qpos[:7], data.qvel[:7]
        if self.live_gaps:   # joint feedback, and the cup pose computed from it, one control step old
            fb = info["c_fb"]
            q_fb, qd_fb, c, z, x = fb[:7], fb[7:14], fb[14:17], fb[17:20], fb[20:23]
        if self.sense in ("perfect", "true_state"):   # oracles: true ball position/velocity, no lag
            bp, bv = data.qpos[self.adr:self.adr + 3], data.qvel[self.vadr:self.vadr + 3]
        if self.sense in ("perfect", "true_spin"):     # oracles: true spin + drag push (else: tracker's estimate)
            side = (jp.cross(info["c_spin"], bv) if self.spin_model == "magnus" else info["c_spin"]) \
                - info["c_cdrag"] * jp.linalg.norm(bv) * bv
        else:
            side = self._a_side(info)
        if self.sense not in ("perfect", "true_state") and self.incup_latch:
            bp = jp.where(info["c_incup"], c, bp)
            bv = jp.where(info["c_incup"], info["c_cupv"], bv)
        if self.obs_ver == "v3":       # the path model the tracker itself uses (or the true one for the oracles)
            if self.sense in ("perfect", "true_spin"):
                e, cd, mag = info["c_spin"], info["c_cdrag"], self.spin_model == "magnus"
            else:
                e, cd, mag = (info["c_x"][6:9] if self.nx == 9 else jp.zeros(3)), self.c_nom, self.mag
            P, t, vP, miss = closest(*flight_path(bp, bv, e, cd, mag), c)
        else:
            P, t, vP, miss = self._predict_acc(bp, bv, c, G + side)
        k1, k2 = jax.random.split(info["c_noise_key"])
        q = q_fb + jax.random.normal(k1, (7,)) * 0.002
        qd = qd_fb + jax.random.normal(k2, (7,)) * 0.03
        if self.obs_ver == "v1":
            return jp.concatenate([q, qd * 0.2, info["c_target"], c, z, x, bp - c, bv * 0.2, bp,
                                   jp.array([data.time]), P - c, jp.array([t]), vP * 0.2, jp.array([miss])])
        # v2: nothing the real system can't know (no time since release); tell the policy how much to trust
        # the ball estimate, and give it recent actions so it can sense the arm's lag.
        lock = info["c_init"].astype(jp.float32)
        t_lock = jp.where(info["c_init"], data.time - info["c_tinit"], 0.0)
        sd = jp.sqrt(jp.clip(jp.diag(info["c_P"])[:6], 0.0, 100.0))
        sd = jp.concatenate([jp.minimum(sd[:3], 1.0) * 10, jp.minimum(sd[3:], 10.0)])
        age = jp.minimum(data.time - info["c_tx"], 1.0) * lock
        if self.sense in ("perfect", "true_state"):
            lock, t_lock, sd, age = jp.float32(1.0), data.time, jp.zeros(6), jp.float32(0.0)
        # live gaps: no ball inputs before the first detection (the tracker's prior would show the release time)
        nb = (lambda v: jp.where(info["c_init"], v, 0.0)) if self.live_gaps else (lambda v: v)
        o = jp.concatenate([q, qd * 0.2, info["c_target"], c, z, x, nb(bp - c), nb(bv * 0.2), nb(bp),
                            jp.array([t_lock]), nb(P - c), nb(jp.array([t])), nb(vP * 0.2), nb(jp.array([miss])),
                            jp.array([lock, age]), sd, info["c_abuf"][0], info["c_abuf"][1]])
        if self.obs_ver != "v3":
            return o, None
        # meeting-point uncertainty: the filter's position covariance carried (constant velocity) to the meeting time,
        # seen across the ball's direction (2 std + correlation) and along it (as a time std); tracker health: the last
        # detection's NIS and the count of rejected detections in a row
        Pm = info["c_P"]
        tau = t + jp.maximum(data.time - info["c_tx"], 0.0)
        S = Pm[:3, :3] + tau * (Pm[:3, 3:6] + Pm[3:6, :3]) + tau * tau * Pm[3:6, 3:6]
        sp = jp.linalg.norm(vP) + 1e-6
        vh = vP / sp
        e1 = jp.cross(vh, jp.array([0.0, 0.0, 1.0])); e1 = e1 / (jp.linalg.norm(e1) + 1e-6)
        E = jp.stack([e1, jp.cross(vh, e1)], axis=1)
        C = E.T @ S @ E
        s1, s2 = jp.sqrt(jp.maximum(C[0, 0], 1e-12)), jp.sqrt(jp.maximum(C[1, 1], 1e-12))
        st = jp.sqrt(jp.maximum(vh @ S @ vh, 0.0)) / sp
        extra = jp.array([jp.minimum(s1, 1.0) * 10, jp.minimum(s2, 1.0) * 10, jp.clip(C[0, 1] / (s1 * s2), -1, 1),
                          jp.minimum(st, 1.0) * 10, jp.minimum(info["c_dbg"][1], 50.0) / 10, info["c_nrej"] / 4.0])
        if self.sense in ("perfect", "true_state"):
            extra = jp.zeros(6)
        return o, nb(extra)

    @property
    def observation_size(self):
        n = {"v1": 48, "v2": 70, "v3": 76}[self.obs_ver] + (SF.NT * SF.NZ if self.shape_on else 0) + ((SC.N_CODE_RIB if self.star_rib else SC.N_CODE_LOFT if self.star_loft else SC.N_CODE) if self.star else 0)
        n += 19 if self.control == "planner" else 0
        if not self.priv:
            return n
        return {"state": (n,), "privileged_state": (n + self.n_priv_extra,)}

    @property
    def n_priv_extra(self):
        return 3 + 3 + 3 + 3 + 1 + 3 + 1 + 3 + 3 + 1 + 5 + 2 + 7 + 3 + 7 * 4 + 1 + 1 + 1 + 3 + 1 + 1 + 9 * self.n_cams   # checked against the real size in archive/oneoff_analyses/_smoke_priv.py

    def _sample_cam(self, key, pos0, az0, el0, roll0, d):
        kc = jax.random.split(key, 24)
        U = lambda k, lo, hi, shape=(): jax.random.uniform(k, shape, minval=lo, maxval=hi)
        cpos = jp.array(pos0) + U(kc[0], -0.15, 0.15, (3,))
        az, el, roll = az0 + U(kc[1], -0.07, 0.07), el0 + U(kc[2], -0.05, 0.05), roll0 + U(kc[3], -0.035, 0.035)
        cf = (W_PX / 2) / jp.tan(U(kc[4], np.deg2rad(64.0), np.deg2rad(78.0)) / 2)
        # calibration accuracy after a checkerboard + arm-target calibration: +-0.15 deg, +-1 cm, focal +-0.5%
        dc = d * self.calib                 # calibration errors scale with self.calib
        e = np.deg2rad(0.15) * dc
        lat = 0.05 + d * U(kc[9], 0.0, 0.08)
        ro = U(kc[10], 0.015, 0.030)
        sn = (0.3 + 0.7 * d) * self.det
        m = self.det_model
        return {"c_cpos": cpos, "c_cR": look_rot(az, el, roll), "c_cf": cf,
                "c_bpos": cpos + dc * U(kc[5], -0.01, 0.01, (3,)),
                "c_bR": look_rot(az + U(kc[6], -1, 1) * e, el + U(kc[7], -1, 1) * e, roll + U(kc[8], -1, 1) * e),
                "c_bf": cf * (1 + dc * U(kc[11], -0.005, 0.005)),
                "c_lat": lat, "c_lat_b": lat + dc * U(kc[12], -0.003, 0.003),
                "c_exp": 0.002 + d * U(kc[13], 0.0, 0.004), "c_ro": ro, "c_ro_b": ro * (1 + dc * U(kc[14], -0.1, 0.1)),
                "c_phase": U(kc[15], 0.0, 1.0 / self.fps),
                "c_sig_c": sn * U(kc[17], *m["sig_c"]), "c_sig_r": sn * U(kc[18], *m["sig_r"]),
                "c_rbias": d * self.det * U(kc[19], *m["rbias"]), "c_pdrop": d * self.det * U(kc[20], *m["pdrop"]),
                "c_pout": m["pout"] * d * self.det}

    # ------------------------------------------------------------------ API
    def reset(self, rng: jax.Array, star_u=None) -> base.State:
        rng, k_q, k_throw, k_dr, k_cam, k_noise, k_cam2 = jax.random.split(rng, 7)
        kd = jax.random.split(k_dr, 12)
        U = lambda k, lo, hi, shape=(): jax.random.uniform(k, shape, minval=lo, maxval=hi)
        q0 = jp.clip(self.q_ready + 0.05 * jax.random.normal(k_q, (7,)), self.lo, self.hi)

        # throw (thrower aims with drag compensation for the TRUE drag; spin/wind adds a side force)
        kt = jax.random.split(k_throw, 8)
        p0 = jp.array([U(kt[0], *self.rx), U(kt[1], *self.ry), U(kt[2], *self.rz)])
        pt = jp.array([U(kt[3], *self.tx), U(kt[4], *self.ty), U(kt[5], *self.tz)])
        T = U(kt[6], *self.ft)
        cd = U(kt[7], 0.45, 0.70)
        mb = U(kd[0], 0.0560, 0.0594)
        c_drag = 0.5 * RHO * cd * jp.pi * self.radius ** 2 / mb
        v0 = (pt - p0 - 0.5 * G * T ** 2) / T
        if self.aim == "exact":     # shooting: correct the release velocity until the drag path ends at the target
            for _ in range(3):
                Pa, _, _ = flight_path(p0, v0, jp.zeros(3), c_drag, False, n=33, T=T)
                v0 = v0 + (pt - Pa[-1]) / T
        else:
            v0 = v0 + c_drag * jp.linalg.norm(v0) * v0 * T / 2
        d = U(kd[9], 0.0, 1.0) ** self.dpow if self.mixed else jp.array(1.0 if self.fixed_d is None else self.fixed_d)
        spin = jax.random.normal(kd[1], (3,)) * (SPIN_S if self.spin_model == "magnus" else 0.3) * d

        info = {"c_mc": U(kd[2], *self.mass_range), "c_mb": mb, "c_diff": d,
                "c_kp": 1 + d * U(kd[3], -0.25, 0.25, (7,)), "c_kv": 1 + d * U(kd[4], -0.3, 0.4, (7,)),
                "c_dd": 0.1 + d * U(kd[5], -0.05, 0.3, (7,)), "c_sr": (self.sr0 * (1 + d * U(kd[6], -0.2, 0.2)) if self.ball_damp is None
                         else self.sr0 * jp.exp(d * U(kd[6], *self.ball_damp))),
                "c_vscale": 1 - d * U(kd[7], 0.0, 0.15),
                "c_adelay": jp.where(U(kd[10], 0.0, 1.0) < d, jax.random.randint(kd[8], (), 0, 4 if self.live_gaps else 3), 0),
                "c_abuf": jp.zeros((4 if self.live_gaps else 3, 7)), "c_spin": spin, "c_cdrag": c_drag,
                "c_tau": self.tau0 * (1 + d * U(kd[11], -0.15, 0.15, (7,))), "c_tf": q0, "c_af": jp.zeros(7)}
        if self.reward_ver == "v2":   # the ball's true flight (until it touches something), for the shaping reward
            Pt, Vt, _ = flight_path(p0, v0, spin, c_drag, self.spin_model == "magnus")
            info["c_tpath"] = jp.concatenate([Pt, Vt], axis=1)
        if self.shape_on:
            ks = jax.random.split(jax.random.fold_in(k_dr, 7))
            if self.shape_coef is not None:
                coef = self.shape_coef
            else:
                coef = jax.random.normal(ks[0], (SF.NT, SF.NZ)) * self.shape_amp
                coef = jp.where(jax.random.uniform(ks[1]) < self.shape_zero_frac, 0.0, coef)
            gp, gq, gs = SF.deform_tiles(coef, self.sh_pos, self.sh_quat, self.sh_size)
            info.update(c_ffd=coef, c_gpos=gp, c_gquat=gq, c_gsize=gs)
        if self.star:
            ks = jax.random.split(jax.random.fold_in(k_dr, 8))
            if star_u is not None:                   # design search: this env's design given explicitly
                u = jp.asarray(star_u, jp.float32)
            elif self.star_code is not None:
                u = self.star_code
            elif self.star_center is not None:       # later co-design rounds: designs near the current best
                u = jp.clip(self.star_center + self.star_spread * jax.random.normal(ks[0], self.star_center.shape), 0, 1)
                if self.star_smooth:
                    u = SC.smoothed_j(u)
                if self.star_rib:                    # ribs: explore the whole rib range around the current wall
                    u = u.at[SC.N_CODE:].set(SC.random_rib(jax.random.fold_in(ks[0], 7)))
            else:
                u = SC.random_code(ks[0], self.star_spread, family="loft" if self.star_loft else "radial")
                if self.star_rib:
                    u = jp.concatenate([u, SC.random_rib(jax.random.fold_in(ks[0], 7))])
            gp, gq, gs, fp, fs = SC.tiles(u)
            m_cup = SC.mass_g(u, self.star_gpc, self.star_print) / 1000 + 0.008
            info.update(c_star=u, c_gpos=gp, c_gquat=gq, c_gsize=gs, c_fsize=fs, c_rest=SC.rest_point(u),
                        c_mc=m_cup * jax.random.uniform(ks[1], minval=0.92, maxval=1.08))
        mx = self._model(info)
        data = mjx.make_data(mx)
        qpos = data.qpos.at[:7].set(q0).at[self.adr:self.adr + 3].set(p0).at[self.adr + 3:self.adr + 7].set(
            jp.array([1.0, 0, 0, 0]))
        qvel = data.qvel.at[self.vadr:self.vadr + 3].set(v0)
        data = data.replace(qpos=qpos, qvel=qvel, ctrl=q0)
        data = mjx.forward(mx, data)

        # cameras: true mount varies around the nominal one; the tracker knows it only to calibration accuracy
        cams = [self._sample_cam(kk, *c, d) for kk, c in zip(jax.random.split(k_cam, self.n_cams), self.cams)]
        info.update({k: jp.stack([c[k] for c in cams]) for k in CAM_KEYS})
        ball = jp.concatenate([data.qpos[self.adr:self.adr + 3], data.qvel[self.vadr:self.vadr + 3]])
        info.update({
            "c_rball": BALL_R + d * U(jax.random.fold_in(k_dr, 99), -0.0008, 0.0008), "c_cam_key": k_cam2, "c_last_n": jp.full((self.n_cams,), -1, jp.int32),
            "c_x": jp.concatenate([P_MEAN, V_MEAN, jp.zeros(self.nx - 6)]), "c_P": jp.eye(self.nx), "c_tx": jp.array(0.0),
            "c_init": jp.array(False), "c_nrej": jp.array(0, jp.int32), "c_tinit": jp.array(0.0),
            "c_hist": jp.tile(jp.append(ball, data.time), (H, 1)), "c_dbg": jp.zeros(11),   # ball state + time
            "c_incup": jp.array(False), "c_cupv": jp.zeros(3), "c_away": jp.array(False),
            "c_rng": rng, "c_target": q0, "c_noise_key": k_noise, "c_cd": cd, "c_T": T,
            "c_prev_a": jp.zeros(7), "c_hold": jp.array(0), "c_prev_cup": self._cup(data)[0],
            "c_prev_z": self._cup(data)[1], "c_reached": jp.array(False),
            "ramp_steps": jp.array(0.0)})   # no c_ prefix: FreshAutoReset keeps it across episodes
        if self.live_gaps:
            kl = jax.random.split(jax.random.fold_in(k_dr, 11), 4)
            dt_phys = self.ctrl_dt / self.n_sub
            t_rel = jp.round(U(kl[0], 0.0, 1.0) / dt_phys) * dt_phys   # on a physics step, so release is exact
            c, z, x = self._cup(data)
            info.update(c_trel=t_rel, c_p0=p0, c_v0=v0, c_blind=U(kl[1], 0.0, 1.0) < 0.05,
                        c_tlost=jp.where(U(kl[2], 0.0, 1.0) < 0.03, t_rel + U(kl[3], 0.3, 0.8) * T, 1e9),
                        c_fb=jp.concatenate([q0, jp.zeros(7), c, z, x]))
        if self.control == "planner":
            info.update(self.planner.new_plan(q0))
        obs = self._obs(data, info)
        metrics = {"caught": jp.array(0.0), "reached": jp.array(0.0), "intercept_r": jp.array(0.0),
                   "hold_r": jp.array(0.0)}
        return base.State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def _planner_action(self, data, info):
        """Planner mode: the plan's action, from the tracker's ball path (sense "perfect": the true one)."""
        if self.sense == "perfect":
            bp, bv = data.qpos[self.adr:self.adr + 3], data.qvel[self.vadr:self.vadr + 3]
            e, cd, mag = info["c_spin"], info["c_cdrag"], self.spin_model == "magnus"
            sigma, locked = jp.array(0.0), jp.array(True)
        else:
            bp, bv = self._ball_now(info, data.time)
            e, cd, mag = (info["c_x"][6:9] if self.nx == 9 else jp.zeros(3)), self.c_nom, self.mag
            sigma, locked = jp.sqrt(jp.trace(info["c_P"][:3, :3]) / 3), info["c_init"]
        path = (*flight_path(bp, bv, e, cd, mag), jp.arange(NG) * (T_GRID / (NG - 1)))
        plan = {k: v for k, v in info.items() if k.startswith("c_plan_")}
        plan, a = self.planner.plan_step(self.kin, plan, path, sigma, data.time, info["c_target"], self.vmax,
                                         self.tau0, self.ctrl_dt, self.q_ready, locked, info["c_incup"])
        return {**info, **plan}, a

    def step(self, state: base.State, action: jax.Array) -> base.State:
        info = dict(state.info)
        residual = jp.zeros(7)
        if self.control == "planner":
            info, a_plan = self._planner_action(state.pipeline_state, info)
            residual = self.residual_scale * jp.clip(action, -1.0, 1.0)
            action = a_plan + residual
        a = jp.clip(action, -1.0, 1.0)
        abuf = jp.concatenate([a[None], info["c_abuf"][:-1]], axis=0)       # command latency 0-2 steps
        info["c_abuf"] = abuf
        a_applied = abuf[info["c_adelay"]]
        if self.act_tau > 0:   # command low-pass
            info["c_af"] = info["c_af"] + (1 - np.exp(-self.ctrl_dt / self.act_tau)) * (a_applied - info["c_af"])
            a_applied = info["c_af"]
        target = jp.clip(info["c_target"] + a_applied * self.vmax * info["c_vscale"] * self.ctrl_dt,
                         self.lo, self.hi)
        mx = self._model(info)
        mb, c_drag, spin = info["c_mb"], info["c_cdrag"], info["c_spin"]
        dt_phys = self.ctrl_dt / self.n_sub
        alpha = jp.where(info["c_tau"] > 0, 1 - jp.exp(-dt_phys / jp.maximum(info["c_tau"], 1e-6)), 1.0)

        # live gaps: this control period lasts n_sub - 1, n_sub or n_sub + 1 physics steps (8, 10 or 12 ms)
        n_run = jax.random.randint(jax.random.fold_in(info["c_noise_key"], 3), (), self.n_sub - 1, self.n_sub + 2)

        def sub(carry, i):
            data0, tf0 = carry
            tf = tf0 + alpha * (target - tf0)        # the arm controller's command smoothing
            v = data0.qvel[self.vadr:self.vadr + 3]
            f = mb * (-c_drag * jp.linalg.norm(v) * v + (jp.cross(spin, v) if self.spin_model == "magnus" else spin))
            data = mjx.step(mx, data0.replace(ctrl=tf, xfrc_applied=data0.xfrc_applied.at[self.ball_body, :3].set(f)))
            if self.live_gaps:
                held = data.time < info["c_trel"] + dt_phys / 2   # still in the thrower's hand: leaves p0 with v0 at c_trel
                data = data.replace(qpos=jp.where(held, data.qpos.at[self.adr:self.adr + 3].set(info["c_p0"]), data.qpos),
                                    qvel=jp.where(held, data.qvel.at[self.vadr:self.vadr + 3].set(info["c_v0"]), data.qvel))
                data, tf = jax.tree.map(lambda a, b: jp.where(i < n_run, a, b), (data, tf), (data0, tf0))
            return (data, tf), None

        n_scan = self.n_sub + 1 if self.live_gaps else self.n_sub
        (data, tf), _ = jax.lax.scan(sub, (state.pipeline_state, info["c_tf"]), jp.arange(n_scan))
        info["c_tf"] = tf

        bp, bv = data.qpos[self.adr:self.adr + 3], data.qvel[self.vadr:self.vadr + 3]
        info["c_hist"] = jp.concatenate([info["c_hist"][1:], jp.concatenate([bp, bv, data.time[None]])[None]], axis=0)
        info["c_noise_key"] = jax.random.split(info["c_noise_key"])[0]
        info["c_target"] = target

        c, z, x_cup = self._cup(data)
        info = self._camera(info, data.time, c)
        cup_v = (c - info["c_prev_cup"]) / (n_run * dt_phys if self.live_gaps else self.ctrl_dt)
        info["c_prev_cup"] = c
        est_p = self._ball_now(info, data.time)[0]
        entered = info["c_init"] & (jp.linalg.norm(est_p - c) < 0.06)
        info["c_incup"] = (info["c_incup"] & ~info["c_away"]) | (entered & ~info["c_away"])
        info["c_cupv"] = cup_v
        dist = jp.linalg.norm(bp - c)
        if self.star:     # general catchers: held = ball centre inside the cup (not just near one rest point)
            Xc = data.xmat[self.cup_body].T @ (bp - data.xpos[self.cup_body])
            in_cup = SC.inside(info["c_star"], Xc)
            held = in_cup & (jp.linalg.norm(bv - cup_v) < 0.4)
        else:
            in_cup = dist < 0.06
            held = (dist < self.hold_r) & (jp.linalg.norm(bv - cup_v) < 0.4)
        hold = jp.where(held, info["c_hold"] + 1, 0)
        info["c_hold"] = hold

        _, t_star, v_star, miss = self._predict(bp, bv, c)     # privileged (true-state) reward shaping
        if self.reward_ver == "v2":   # until the ball first reaches the cup: its true path (drag + spin) from reset
            tp = info["c_tpath"]
            t_flight = data.time - (info["c_trel"] if self.live_gaps else 0.0)
            valid = jp.arange(NG) * (T_GRID / (NG - 1)) >= t_flight
            mag = self.spin_model == "magnus"
            A = jax.vmap(lambda vv: G - info["c_cdrag"] * jp.linalg.norm(vv) * vv
                         + (jp.cross(info["c_spin"], vv) if mag else info["c_spin"]))(tp[:, 3:])
            _, tc, vc, mc = closest(tp[:, :3], tp[:, 3:], A, c, valid)
            use = ~info["c_reached"] & jp.any(valid)
            t_star, v_star, miss = jp.where(use, tc - t_flight, t_star), jp.where(use, vc, v_star), jp.where(use, mc, miss)
        in_flight = (t_star > 0.0) & (~held)
        r_intercept = 0.5 * jp.exp(-(miss / 0.08) ** 2) * in_flight
        r_near = 0.3 * jp.exp(-(dist / 0.15) ** 2)
        vhat = v_star / (jp.linalg.norm(v_star) + 1e-6)
        r_align = 0.2 * jp.maximum(0.0, z @ (-vhat)) * jp.exp(-(miss / 0.15) ** 2) * (~held)
        r_hold = 2.0 * held
        if self.cushion > 0 and self.cushion_mode == "give":
            # "give and cradle": just before entry, move the cup WITH the ball (along its direction, up to 1.5 m/s,
            # about what the real arm can do); once inside, reward the relative speed falling - linear shape, so
            # there is a signal at real 5-7 m/s impacts (the Gaussian "match" version below is ~0 there)
            # give window = the last 0.25 s before the predicted arrival (~25 control steps; the ball covers its
            # last 20 cm in ~3 steps, too short for the arm to accelerate), only while the cup is on target,
            # along the ball's predicted arrival direction
            dhat = v_star / (jp.linalg.norm(v_star) + 1e-6)
            window = in_flight & (t_star < 0.25) & ~in_cup
            r_give = jp.clip(cup_v @ dhat, 0.0, 1.5) / 1.5 * window * jp.exp(-(miss / 0.05) ** 2)
            r_cradle = jp.clip(1.0 - jp.linalg.norm(bv - cup_v) / 6.0, 0.0, 1.0) * (in_cup & ~held)
            reward_c = self.cushion * (r_give + r_cradle)
        elif self.cushion > 0:    # "match" (v1): near/in the cup, move with the ball -- in practice no signal at real speeds
            near = (dist < 0.08) | in_cup
            reward_c = self.cushion * near * jp.exp(-(jp.linalg.norm(bv - cup_v) / 1.5) ** 2) * (~held)
        else:
            reward_c = 0.0
        p_act = 0.01 * jp.sum((a - info["c_prev_a"]) ** 2)
        p_vel = self.joint_vel_cost * jp.sum(data.qvel[:7] ** 2)
        p_low = jp.where(c[2] < 0.15, 1.0, 0.0)
        ramp = jp.clip(info["ramp_steps"] / self.effort_ramp, 0.0, 1.0) if self.effort_ramp > 0 else 1.0
        p_move = ramp * (self.effort * jp.linalg.norm(cup_v) * self.ctrl_dt
                         + self.rot_effort * jp.arccos(jp.clip(z @ info["c_prev_z"], -1.0, 1.0))
                         + self.still * (cup_v @ cup_v) * (hold >= 10))
        info["c_prev_z"], info["ramp_steps"] = z, info["ramp_steps"] + 1
        r_task = r_intercept + r_near + r_align + r_hold + reward_c
        if self.live_gaps:   # never-seen throws: nothing to catch, so pay for holding the ready pose
            r_ready = 0.5 * jp.exp(-(jp.linalg.norm(data.qpos[:7] - self.q_ready) / 0.2) ** 2)
            r_task = jp.where(info["c_blind"], r_ready, r_task)
        reward = r_task - p_act - p_vel - p_low - p_move - self.residual_penalty * jp.sum(residual ** 2)
        info["c_prev_a"] = a

        bad = jp.any(~jp.isfinite(data.qpos)) | jp.any(~jp.isfinite(data.qvel))
        hit_floor = bp[2] < self.radius + 0.01
        flew_off = (jp.linalg.norm(bp[:2]) > 2.5) & (data.time > info["c_T"] + (info["c_trel"] if self.live_gaps else 0.0))
        done = (hit_floor | flew_off | bad).astype(jp.float32)
        reward = jp.where(bad, 0.0, reward)

        obs = self._obs(data, info)
        if self.live_gaps:   # what the next observation's joint feedback will show
            info["c_fb"] = jp.concatenate([data.qpos[:7], data.qvel[:7], c, z, x_cup])
        first_reach = ((dist < 0.06) | in_cup) & (~info["c_reached"])
        info["c_reached"] = info["c_reached"] | (dist < 0.06) | in_cup
        metrics = {"caught": (hold == 50).astype(jp.float32), "reached": first_reach.astype(jp.float32),
                   "intercept_r": r_intercept, "hold_r": r_hold}
        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done, metrics=metrics, info=info)
