"""Tennis-ball detector for the real webcams -> (u, v, radius) in pixels, the same output the simulator models.

Colour mask (HSV) -> blobs -> best round blob near the predicted position -> centre and radius from an ellipse fit:
motion blur stretches the ball along its motion, so the minor axis (not the area) gives the true diameter and the
ellipse centre the true centre. Optional background subtraction rejects static yellow things during catching
(off for calibration, where the ball sits still in the cup).

    & $py rig/cameras/ball_detector.py --cam 0                 # live view with overlay (q quits); press t to re-tune on the ball
    & $py rig/cameras/ball_detector.py --video clip.mp4        # same on a recording
Accuracy check on simulated camera frames (WSL): python rig/cameras/ball_detector.py --sim_test
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
TUNE_FILE = HERE / "calib" / "ball_hsv.json"
DEFAULT_HSV = dict(lo=[25, 80, 80], hi=[50, 255, 255])        # yellow-green tennis ball (OpenCV H is 0..180)


class BallDetector:
    def __init__(self, hsv=None, use_bg=False, min_r=2.0, max_r=80.0):
        hsv = hsv or (json.loads(TUNE_FILE.read_text()) if TUNE_FILE.exists() else DEFAULT_HSV)
        self.lo, self.hi = np.array(hsv["lo"], np.uint8), np.array(hsv["hi"], np.uint8)
        self.bg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=25, detectShadows=False) if use_bg else None
        self.min_r, self.max_r = min_r, max_r
        self.k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, self.lo, self.hi)
        if self.bg is not None:
            fg = self.bg.apply(bgr)
            m = cv2.bitwise_and(m, cv2.dilate(fg, self.k, iterations=2))
        return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k), cv2.MORPH_CLOSE, self.k)

    def detect(self, bgr, predict=None, gate=150.0):
        """-> (u, v, r, score) or None. predict: (u, v) expected position (tracker), gate: search radius (px)."""
        m = self.mask(bgr)
        x0 = y0 = 0
        if predict is not None:                      # search only near the prediction (faster, fewer false hits)
            h, w = m.shape
            x0, y0 = int(max(0, predict[0] - gate)), int(max(0, predict[1] - gate))
            m = m[y0:int(min(h, predict[1] + gate)), x0:int(min(w, predict[0] + gate))]
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best = None
        for c in cs:
            a = cv2.contourArea(c)
            if a < np.pi * self.min_r ** 2 * 0.5:
                continue
            if len(c) >= 6:
                (cx, cy), (d1, d2), _ = cv2.fitEllipse(c)
                r = min(d1, d2) / 2
            else:
                (cx, cy), r = cv2.minEnclosingCircle(c)
            if not (self.min_r <= r <= self.max_r):
                continue
            fill = a / (np.pi * max(d1, d2) * min(d1, d2) / 4) if len(c) >= 6 else 1.0    # 1 = clean ellipse
            score = fill * min(1.0, r / 4)
            if predict is not None:
                score *= np.exp(-((cx + x0 - predict[0]) ** 2 + (cy + y0 - predict[1]) ** 2) / (2 * (gate / 2) ** 2))
            if best is None or score > best[3]:
                best = (cx + x0, cy + y0, r, score)
        return best


def tune(bgr, u, v, r, path=TUNE_FILE):
    """Set the HSV window from the pixels of a ball at a known spot (u, v, r): the 5-95 % range, padded."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[:hsv.shape[0], :hsv.shape[1]]
    px = hsv[(xx - u) ** 2 + (yy - v) ** 2 < (0.7 * r) ** 2]
    lo = np.percentile(px, 5, axis=0) - [6, 40, 50]; hi = np.percentile(px, 95, axis=0) + [6, 40, 50]
    out = dict(lo=np.clip(lo, 0, 255).astype(int).tolist(), hi=np.clip(hi, 0, [180, 255, 255]).astype(int).tolist())
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(out))
    return out


def open_cam(i, w=1920, h=1080, fps=60):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(i)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h); cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)        # manual exposure: short shutter = less blur (DirectShow value)
    return cap


def live(src, use_bg):
    cap = open_cam(src) if isinstance(src, int) else cv2.VideoCapture(src)
    det = BallDetector(use_bg=use_bg); t0, n = time.time(), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        d = det.detect(f); n += 1
        if d:
            cv2.circle(f, (int(d[0]), int(d[1])), int(d[2]), (0, 0, 255), 2)
        cv2.putText(f, f"{n / (time.time() - t0):.0f} fps  {f.shape[1]}x{f.shape[0]}  "
                       f"{'ball r=%.1f px' % d[2] if d else 'no ball'}  (t: tune on ball, q: quit)",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow("ball", cv2.resize(f, None, fx=0.5, fy=0.5))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("t"):
            x, y, w, h = cv2.selectROI("ball", cv2.resize(f, None, fx=0.5, fy=0.5)); cv2.destroyWindow("ball")
            if w > 0:
                print("tuned:", tune(f, 2 * (x + w / 2), 2 * (y + h / 2), min(w, h)))
                det = BallDetector(use_bg=use_bg)


def sim_test(n_frames=150, scale=1.0):
    """Render the simulated webcam (true pose/lens, motion blur by frame averaging) and score the detector."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
    import mujoco
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from catch import cam_env as CE
    m = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene_r3.xml"))
    m.vis.global_.offwidth = m.vis.global_.offheight = 2000
    d = mujoco.MjData(m)
    W, H = int(CE.W_PX * scale), int(CE.H_PX * scale)
    r = mujoco.Renderer(m, H, W)
    rng = np.random.default_rng(0)
    R = np.asarray(CE.look_rot(CE.CAM_AZ, CE.CAM_EL, CE.CAM_ROLL)); pos = np.array(CE.CAM_POS)
    f = (CE.W_PX / 2) / np.tan(CE.HFOV / 2)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # MuJoCo free camera can't roll: render an equivalent upright (landscape) camera and use its own projection
    fwd = R[:, 2]; cam.lookat[:] = pos + fwd; cam.distance = 1.0
    cam.azimuth = np.degrees(np.arctan2(fwd[1], fwd[0])); cam.elevation = np.degrees(np.arcsin(fwd[2]))
    fovy = m.vis.global_.fovy
    fpx = (H / 2) / np.tan(np.radians(fovy) / 2)
    az, el = np.radians(cam.azimuth), np.radians(cam.elevation)
    Rl = np.asarray(CE.look_rot(az, el, 0.0))
    det = BallDetector(); errs, rerr, miss, duv = [], [], 0, []
    bid = m.body("ball").id; jadr = m.jnt_qposadr[m.body_jntadr[bid]]
    tuned = False
    for i in range(n_frames):
        p0 = np.array([rng.uniform(1.0, 4.5), rng.uniform(-0.8, 0.8), rng.uniform(0.6, 2.4)])
        v = np.array([-5.0, rng.uniform(-1, 1), rng.uniform(-3, 3)])
        exp = 0.004; acc = np.zeros((H, W, 3))
        for k in range(4):                                   # 4 sub-frames over the exposure = motion blur
            d.qpos[jadr:jadr + 3] = p0 + v * exp * (k / 3 - 0.5); mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam); acc += r.render()
        img = cv2.cvtColor((acc / 4).astype(np.uint8), cv2.COLOR_RGB2BGR)
        pc = Rl.T @ (p0 - pos)
        if pc[2] <= 0.3:
            continue
        u, vv, rr = W / 2 + fpx * pc[0] / pc[2], H / 2 + fpx * pc[1] / pc[2], fpx * 0.0335 / pc[2]
        if not (rr < u < W - rr and rr < vv < H - rr):
            continue
        if not tuned:
            det = BallDetector(hsv=tune(img, u, vv, rr, path=HERE / "calib" / "ball_hsv_sim.json")); tuned = True
        out = det.detect(img)
        if out is None or np.hypot(out[0] - u, out[1] - vv) > 3 * rr:
            miss += 1; continue
        errs.append(np.hypot(out[0] - u, out[1] - vv)); rerr.append(out[2] - rr); duv.append((out[0] - u, out[1] - vv))
    errs, rerr = np.array(errs), np.array(rerr)
    print(f"sim test ({W}x{H}, ball {2 * fpx * 0.0335 / 4.5:.0f}-{2 * fpx * 0.0335 / 1.2:.0f} px wide, 4 ms exposure blur): "
          f"{len(errs)} detected, {miss} missed | centre error median {np.median(errs):.2f} px, p90 {np.percentile(errs, 90):.2f} px"
          f" | radius error median {np.median(rerr):+.2f} px (sd {np.std(rerr):.2f})")
    duv = np.array(duv); print(f"signed centre error: mean du {duv[:,0].mean():+.2f} dv {duv[:,1].mean():+.2f} px; after removing the mean: median {np.median(np.hypot(*(duv - duv.mean(0)).T)):.2f} px")
    print("simulator assumes: centre noise 0.3-1.5 px (+ blur), radius noise 0.3-1.0 px, radius bias up to +-0.6 px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=None); ap.add_argument("--video", default=None)
    ap.add_argument("--bg", action="store_true", help="background subtraction (moving balls only)")
    ap.add_argument("--sim_test", action="store_true"); ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    if a.sim_test:
        sim_test(scale=a.scale)
    else:
        live(a.cam if a.cam is not None else a.video, a.bg)
