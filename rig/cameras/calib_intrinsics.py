"""Step 1 of camera calibration: lens (intrinsics) per webcam, from a printed checkerboard.

Print a checkerboard (default 9x6 inner corners, 25 mm squares; measure the printed square size!) and tape it flat to
a board. Run, then hold the board at ~25 different positions/tilts filling the whole image (corners and edges too).
Space grabs a frame when the board is found; q finishes. Uses the same 1920x1080 MJPG mode as catching.

    & $py rig/cameras/calib_intrinsics.py --cam 0 --square_mm 25
    & $py rig/cameras/calib_intrinsics.py --images "shots/cam0_*.png" --out cam0      # offline from saved images
Saves rig/cameras/calib/cam<N>_intrinsics.json (K, distortion, RMS reprojection error; aim for < 0.4 px).
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
import cv2
from ball_detector import open_cam

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=None); ap.add_argument("--images", default=None)
    ap.add_argument("--out", default=None); ap.add_argument("--cols", type=int, default=9); ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square_mm", type=float, default=25.0); ap.add_argument("--n", type=int, default=25)
    a = ap.parse_args()
    pat = (a.cols, a.rows)
    obj = np.zeros((a.cols * a.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[:a.cols, :a.rows].T.reshape(-1, 2) * a.square_mm / 1000
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    P2, P3, size = [], [], None

    def add(img):
        nonlocal size
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); size = g.shape[::-1]
        ok, c = cv2.findChessboardCornersSB(g, pat, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            P2.append(c.astype(np.float32)); P3.append(obj)
        return ok, c
    if a.images:
        for f in sorted(glob.glob(a.images)):
            print(f, add(cv2.imread(f))[0])
    else:
        cap = open_cam(a.cam)
        while len(P2) < a.n:
            ok, img = cap.read()
            if not ok:
                continue
            show = img.copy()
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            found, c = cv2.findChessboardCornersSB(cv2.resize(g, None, fx=0.5, fy=0.5), pat)
            if found:
                cv2.drawChessboardCorners(show, pat, c * 2, True)
            cv2.putText(show, f"{len(P2)}/{a.n} views  (space: grab, q: done)", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.imshow("intrinsics", cv2.resize(show, None, fx=0.5, fy=0.5))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord(" ") and found:
                print("view", len(P2) + 1, "ok" if add(img)[0] else "rejected (full-res corners not found)")
    if len(P2) < 8:
        raise SystemExit(f"only {len(P2)} good views; need >= 8 (25 recommended)")
    rms, K, dist, _, _ = cv2.calibrateCamera(P3, P2, size, None, None, flags=cv2.CALIB_FIX_K3, criteria=crit)
    hfov = np.degrees(2 * np.arctan(size[0] / 2 / K[0, 0]))
    name = a.out or f"cam{a.cam}"
    out = HERE / "calib" / f"{name}_intrinsics.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(K=K.tolist(), dist=dist.ravel().tolist(), size=list(size), rms_px=rms,
                                   hfov_deg=hfov, views=len(P2)), indent=1))
    print(f"{out}: RMS {rms:.3f} px ({'good' if rms < 0.4 else 'redo with more varied views'}), "
          f"focal {K[0, 0]:.0f} px, horizontal FOV {hfov:.1f} deg, {len(P2)} views")


if __name__ == "__main__":
    main()
