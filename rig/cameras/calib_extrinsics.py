"""Step 2 of camera calibration: where each webcam is (pose in the arm's base frame), using the ball in the cup.

The tennis ball sits in the catcher (stick it on the cup floor with a pea of Blu-Tack so it can't roll). You move
the arm to ~30 poses spread over the catching space (high/low, left/right, near/far, cup tilted up to ~40 deg),
using whatever you normally use to move it (web UI jog / teach mode). THIS SCRIPT NEVER MOVES THE ARM: it only reads
the joint angles. At each pose press space: it checks the arm is still, averages the joints, and detects the ball
in both cameras with the same detector used for catching (so its small lighting bias is calibrated out too).
Forward kinematics (models/scene_r3.xml, the round-3 cup) gives the ball's 3D position; a bundle adjustment then
solves both camera poses + where exactly the ball sits in the cup.

    & $py rig/cameras/calib_extrinsics.py --cams 0 1                 # capture + solve (needs cam0/cam1 intrinsics first)
    & $py rig/cameras/calib_extrinsics.py --solve rig/cameras/calib/extrinsics_log.json      # re-solve a saved capture
    python rig/cameras/calib_extrinsics.py --synthetic            # self-test on simulated data (no hardware)
Saves rig/cameras/calib/cam<N>_extrinsics.json and prints the accuracy reached vs what the simulator assumed.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BALL_R = 0.0335
SIM_CAL = dict(rot_deg=0.15, pos_mm=10.0)          # what the simulator assumed (calib = 1): +-0.15 deg, +-1 cm


class FK:
    """Ball centre in the base frame for given joints = the cup_center site (ball resting in the cup) + offset."""
    def __init__(self, scene=ROOT / "models/scene_r3.xml"):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(scene)); self.d = mujoco.MjData(self.m)
        self.site = self.m.site("cup_center").id

    def __call__(self, q, off=np.zeros(3)):
        self.d.qpos[:7] = q; self.mj.mj_kinematics(self.m, self.d)
        R = self.d.site_xmat[self.site].reshape(3, 3).copy()
        return self.d.site_xpos[self.site].copy() + R @ off, R


def solve(poses, intr, fk, verbose=True):
    """poses: [{q, det: {cam: [u, v, r]}}]; intr: {cam: (K, dist)} -> per-camera (R_c2w, pos), offset, report."""
    cams = sorted(intr)
    base = [fk(np.array(p["q"])) for p in poses]
    X0 = np.array([b[0] for b in base])
    sol = {}
    for c in cams:                                          # initial guess per camera: RANSAC PnP
        idx = [i for i, p in enumerate(poses) if str(c) in p["det"]]
        uv = np.array([poses[i]["det"][str(c)][:2] for i in idx], np.float64)
        ok, rv, tv, inl = cv2.solvePnPRansac(X0[idx], uv, intr[c][0], intr[c][1], reprojectionError=6.0,
                                             flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise SystemExit(f"camera {c}: PnP failed ({len(idx)} detections)")
        sol[c] = np.concatenate([rv.ravel(), tv.ravel()])

    def unpack(x):
        return {c: x[6 * k:6 * k + 6] for k, c in enumerate(cams)}, x[6 * len(cams):]

    def resid(x):
        cp, off = unpack(x)
        X = np.array([b[0] + b[1] @ off for b in base]); out = []
        for c in cams:
            for i, p in enumerate(poses):
                if str(c) in p["det"]:
                    uv, _ = cv2.projectPoints(X[i:i + 1], cp[c][:3], cp[c][3:], intr[c][0], intr[c][1])
                    out.append(uv.ravel() - np.array(p["det"][str(c)][:2]))
        return np.concatenate(out + [off / 0.02])            # weak prior: ball within ~2 cm of the nominal rest point
    x0 = np.concatenate([sol[c] for c in cams] + [np.zeros(3)])
    r = least_squares(resid, x0, loss="soft_l1", f_scale=2.0)
    cp, off = unpack(r.x)
    res = r.fun[:-3].reshape(-1, 2); err = np.hypot(res[:, 0], res[:, 1])
    sig = np.sqrt(np.mean(res ** 2))
    cov = np.linalg.pinv(r.jac.T @ r.jac) * sig ** 2        # parameter uncertainty from the fit
    out = {}
    for k, c in enumerate(cams):
        Rw2c = cv2.Rodrigues(cp[c][:3])[0]; pos = -Rw2c.T @ cp[c][3:]
        rot_sd = np.degrees(np.sqrt(np.trace(cov[6 * k:6 * k + 3, 6 * k:6 * k + 3]) / 3))
        # camera-centre uncertainty (mm), propagated from rvec/tvec covariance numerically
        J = np.zeros((3, 6)); e = 1e-6
        for j in range(6):
            dx = np.zeros(6); dx[j] = e; v = cp[c] + dx
            J[:, j] = (-cv2.Rodrigues(v[:3])[0].T @ v[3:] - pos) / e
        pos_sd = 1000 * np.sqrt(np.trace(J @ cov[6 * k:6 * k + 6, 6 * k:6 * k + 6] @ J.T) / 3)
        out[c] = dict(R_cam2world=Rw2c.T.tolist(), pos=pos.tolist(), K=intr[c][0].tolist(), dist=np.ravel(intr[c][1]).tolist(),
                      rot_sd_deg=float(rot_sd), pos_sd_mm=float(pos_sd))
        if verbose:
            print(f"camera {c}: at {np.round(pos, 3).tolist()} m | uncertainty: angle {rot_sd:.3f} deg, position {pos_sd:.1f} mm")
    if verbose:
        print(f"reprojection error: median {np.median(err):.2f} px, p95 {np.percentile(err, 95):.2f} px over {len(err)} detections"
              f" | ball sits {np.round(off * 1000, 1).tolist()} mm from the nominal rest point (cup frame)")
        worst = max(max(o["rot_sd_deg"] / SIM_CAL["rot_deg"], o["pos_sd_mm"] / SIM_CAL["pos_mm"]) for o in out.values())
        print(f"vs the simulator's assumption (+-{SIM_CAL['rot_deg']} deg, +-{SIM_CAL['pos_mm']:.0f} mm): "
              f"calibration error scale ~{worst:.2f} (1 = as assumed; 0.33 was worth about +2 catch points)")
        cs = sorted(out)
        for i, a in enumerate(cs):   # cross-check: compare with a tape measurement between the lens centres
            for b in cs[i + 1:]:
                print(f"camera {a} to camera {b}: {1000 * np.linalg.norm(np.subtract(out[a]['pos'], out[b]['pos'])):.0f} mm "
                      f"between lens centres (tape-measure it: more than ~10 mm off means a bad calibration or a moved camera)")
    return out, off, err


def capture(cams, n_target):
    sys.path.insert(0, str(ROOT / "rig" / "arm"))
    from nero_link import connect, joints                 # read-only use: connect + read joint angles
    from ball_detector import BallDetector, open_cam
    robot = connect(1.5)
    caps = {c: open_cam(c) for c in cams}
    det = BallDetector(use_bg=False)
    log = []
    print("Move the arm to a pose (cup roughly upright, ball visible to both cameras), then press space in the window. q = finish.")
    while True:
        frames = {c: caps[c].read()[1] for c in cams}
        show = []
        for c in cams:
            f = frames[c].copy(); d = det.detect(f)
            if d:
                cv2.circle(f, (int(d[0]), int(d[1])), int(d[2]) + 4, (0, 0, 255), 3)
            cv2.putText(f, f"cam {c}  poses {len(log)}/{n_target}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            show.append(cv2.resize(f, (480, 270)))
        cv2.imshow("extrinsics", np.concatenate(show, 0))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k != ord(" "):
            continue
        qs = []
        for _ in range(15):
            qs.append(joints(robot)); time.sleep(0.02)
        qs = np.array([q for q in qs if q is not None])
        if len(qs) < 5 or np.ptp(qs, axis=0).max() > 0.002:
            print("  arm not still (or no joint feedback): try again"); continue
        dets = {}
        for c in cams:
            ds = [det.detect(caps[c].read()[1]) for _ in range(7)]
            ds = np.array([d[:3] for d in ds if d])
            if len(ds) >= 4 and np.ptp(ds[:, :2], axis=0).max() < 1.5:
                dets[str(c)] = np.median(ds, axis=0).tolist()
        if len(dets) == 0:
            print("  ball not seen steadily in any camera: skipped"); continue
        log.append(dict(q=qs.mean(0).tolist(), det=dets))
        print(f"  pose {len(log)}: seen by cameras {list(dets)}")
    return log


def synthetic(n=30, seed=0, noise_px=0.4, bias_px=(0.0, -1.4)):
    """Self-test: true cameras near the simulator's mounts, random upright-cup poses, detector noise + shading bias."""
    sys.path.insert(0, str(ROOT))
    from catch import cam_env as CE
    rng = np.random.default_rng(seed); fk = FK()
    lo, hi = fk.m.jnt_range[:7, 0], fk.m.jnt_range[:7, 1]
    true, intr = {}, {}
    for c, (pos, az) in enumerate([(CE.CAM_POS, CE.CAM_AZ), ((CE.CAM_POS[0], -CE.CAM_POS[1], CE.CAM_POS[2]), -CE.CAM_AZ)]):
        R = np.asarray(CE.look_rot(az + rng.normal(0, 0.03), CE.CAM_EL + rng.normal(0, 0.03), CE.CAM_ROLL))
        f = (CE.W_PX / 2) / np.tan(np.radians(70) / 2)
        K = np.array([[f, 0, CE.W_PX / 2], [0, f, CE.H_PX / 2], [0, 0, 1]])
        true[c] = (R, np.array(pos) + rng.normal(0, 0.05, 3)); intr[c] = (K, np.zeros(5))
    off_true = np.array([0.003, -0.004, 0.006])
    poses = []
    while len(poses) < n:
        q = rng.uniform(lo, hi)
        X, Rc = fk(q, off_true)
        if Rc[2, 2] < 0.75 or X[2] < 0.5 or X[0] < -0.2:      # cup upright within ~40 deg, in front of the arm
            continue
        det = {}
        for c, (R, p) in true.items():
            pc = R.T @ (X - p)
            if pc[2] < 0.3:
                continue
            K = intr[c][0]; u = K[0, 0] * pc[0] / pc[2] + K[0, 2]; v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
            if 0 < u < CE.W_PX and 0 < v < CE.H_PX:
                det[str(c)] = [u + rng.normal(0, noise_px) + bias_px[0], v + rng.normal(0, noise_px) + bias_px[1],
                               K[0, 0] * BALL_R / pc[2]]
        if len(det) == 2:
            poses.append(dict(q=q.tolist(), det=det))
    out, off, _ = solve(poses, intr, fk)
    for c, (R, p) in true.items():
        Re = np.array(out[c]["R_cam2world"]); pe = np.array(out[c]["pos"])
        ang = np.degrees(np.arccos(np.clip((np.trace(Re.T @ R) - 1) / 2, -1, 1)))
        print(f"  TRUE error camera {c}: angle {ang:.3f} deg, position {1000 * np.linalg.norm(pe - p):.1f} mm")
    print(f"  ball offset: true {np.round(off_true * 1000, 1).tolist()} mm, found {np.round(off * 1000, 1).tolist()} mm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", type=int, nargs="+", default=[0, 1]); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--solve", default=None); ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    if a.synthetic:
        for n in (15, 30, 60):
            print(f"--- synthetic test, {n} poses, 0.4 px noise + 1.4 px lighting bias ---"); synthetic(n)
        return
    intr = {}
    for c in a.cams:
        j = json.loads((HERE / "calib" / f"cam{c}_intrinsics.json").read_text())
        intr[c] = (np.array(j["K"]), np.array(j["dist"]))
    log_path = HERE / "calib" / "extrinsics_log.json"
    if a.solve:
        poses = json.loads(Path(a.solve).read_text())
    else:
        poses = capture(a.cams, a.n)
        log_path.write_text(json.dumps(poses))
        print(f"saved {len(poses)} poses to {log_path}")
    out, off, err = solve(poses, intr, FK())
    for c, o in out.items():
        (HERE / "calib" / f"cam{c}_extrinsics.json").write_text(json.dumps(dict(o, ball_offset_m=off.tolist()), indent=1))
    print("saved rig/cameras/calib/cam<N>_extrinsics.json")


if __name__ == "__main__":
    main()
