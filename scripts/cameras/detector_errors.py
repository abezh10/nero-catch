"""Measure the ball detector (rig/cameras/ball_detector.py) on labelled frames and fit catch/cam_env.py's
detector-error model to what it really does, instead of to guesses.

    python scripts/cameras/detector_errors.py runs/camera_data/synth_r3

Every frame runs twice: tracking (search window around the truth plus 20 px of noise, like the tracker's prediction)
and first lock (whole frame, no prediction). The HSV window is tuned once per throw on its clearest views of the ball: each throw is its own
room, and the rig is tuned once per room. A detection is the ball if it lies within max(2 r + blur, 10) px of the true centre; otherwise it is an
outlier, and "static" if it repeats within 10 px in another frame of the same throw and camera (a yellow-green thing
in the room, not random noise). Writes runs/eval/detector_<set>.json (named like the cam_env constants) and .out.

    ... --net runs/ball_net/synth_r3     # the learned detector (scripts/cameras/ball_net.py) on the throws it never
                                         # saw instead -> runs/eval/detector_<set>_net.json
    ... --held_out 6                     # the colour detector on those same throws -> detector_<set>_test6.json
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "rig" / "cameras"), str(ROOT / "scripts" / "cameras")]
from ball_detector import BallDetector  # noqa: E402

# what catch/cam_env.py assumes now (per-camera ranges are drawn per throw at full difficulty)
ASSUMED = dict(sig_c=[0.3, 1.5], sig_r=[0.3, 1.0], blur_c=0.15, blur_r=0.10, rbias=[-0.6, 0.6], pdrop=[0.02, 0.15],
               p_det_hidden=0.3, pout=0.01)


def robust_std(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def fit_noise(err, blur, bins):
    """Per-axis error std as a + b * blur: robust std per blur bin, then a least-squares line through the bins."""
    idx = np.digitize(blur, bins)
    pts = [(blur[idx == k].mean(), robust_std(err[idx == k])) for k in range(1, len(bins)) if (idx == k).sum() >= 20]
    if len(pts) < 2:
        return robust_std(err), 0.0
    x, y = np.array(pts).T
    b, a = np.polyfit(x, y, 1)
    return float(a), float(b)


def rate_by(x, hit, bins):
    idx = np.digitize(x, bins)
    return [[round(float(x[idx == k].mean()), 2), round(1.0 - float(hit[idx == k].mean()), 3), int((idx == k).sum())]
            for k in range(1, len(bins)) if (idx == k).sum() >= 10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--net", default=None, help="learned detector run dir instead of the colour detector")
    ap.add_argument("--held_out", type=int, default=None,
                    help="score only throws with throw %% K == K - 1 (the learned detector's test rooms; the default with --net)")
    a = ap.parse_args()
    set_dir = Path(a.set_dir)
    L = [json.loads(line) for line in (set_dir / "labels.jsonl").open()]
    rng = np.random.default_rng(a.seed)
    img = lambda lab: cv2.imread(str(set_dir / lab["image"]))
    # one HSV window per throw (= per room) from its 10 sharpest clear views: 5-95 % of the pixels inside 0.7 r, padded
    def window(labs):
        px = []
        for lab in labs:
            u, v, r = lab["uvr"]
            hsv = cv2.cvtColor(img(lab), cv2.COLOR_BGR2HSV)
            yy, xx = np.mgrid[:hsv.shape[0], :hsv.shape[1]]
            px.append(hsv[(xx - u) ** 2 + (yy - v) ** 2 < (0.7 * r) ** 2])
        px = np.concatenate(px)
        return dict(lo=np.clip(np.percentile(px, 5, 0) - [6, 40, 50], 0, 255).astype(int).tolist(),
                    hi=np.clip(np.percentile(px, 95, 0) + [6, 40, 50], 0, [180, 255, 255]).astype(int).tolist())
    wins = {}
    for t in sorted({lab["throw"] for lab in L}) if not a.net else []:
        views = sorted((lab for lab in L if lab["throw"] == t and lab["visible"] > 0.9 and lab["uvr"][2] > 6),
                       key=lambda lab: lab["blur_px"])[:10]
        if views:
            wins[t] = window(views)
    det = {t: BallDetector(hsv=w) for t, w in wins.items()}
    hsv_win = {k: np.median([w[k] for w in wins.values()], 0).astype(int).tolist() for k in ("lo", "hi")} if wins else None
    if a.net:
        from ball_net import BallNet
        net = BallNet(a.net)
        det = {t: net for t in {lab["throw"] for lab in L}}
    K = a.held_out or (net.held_out if a.net else None)
    det = {t: d for t, d in det.items() if K is None or t % K == K - 1}
    name = set_dir.name + ("_net" if a.net else f"_test{K}" if K else "")
    rows = []
    for lab in [lab for lab in L if lab["throw"] in det]:
        u, v, r = lab["uvr"]
        im = img(lab)
        d = det[lab["throw"]]
        tr = d.detect(im, predict=(u + rng.normal(0, 20), v + rng.normal(0, 20)))
        fl = d.detect(im)
        rows.append([lab["throw"], lab["cam"], lab["frame"], u, v, r, lab["blur_px"], lab["visible"],
                     *(tr[:3] if tr else (np.nan,) * 3), *(fl[:3] if fl else (np.nan,) * 3)])
    R = np.array(rows, float)
    th, cam, _, u, v, r, blur, vis = R[:, :8].T
    du, dv, dr = R[:, 8] - u, R[:, 9] - v, R[:, 10] - r
    in_frame = (u > 0) & (u < 1920) & (v > 0) & (v < 1080)
    near = lambda eu, ev: np.hypot(eu, ev) < np.maximum(2 * r + blur, 10)
    got = ~np.isnan(R[:, 8])
    hit = got & near(du, dv)
    out = got & ~hit
    fl_got = ~np.isnan(R[:, 11])
    fl_hit = fl_got & near(R[:, 11] - u, R[:, 12] - v)
    fl_out = fl_got & ~fl_hit
    static = np.zeros(len(R), bool)                  # first-lock outliers repeating at one spot within a throw + camera
    for i in np.nonzero(fl_out)[0]:
        same = fl_out & (th == th[i]) & (cam == cam[i]) & (np.arange(len(R)) != i)
        static[i] = np.any(np.hypot(R[same, 11] - R[i, 11], R[same, 12] - R[i, 12]) < 10)
    clear = in_frame & (vis > 0.9)
    m = hit & clear
    a_c, b_c = fit_noise(np.concatenate([du[m], dv[m]]), np.concatenate([blur[m], blur[m]]), np.linspace(0, 30, 11))
    a_r, b_r = fit_noise(dr[m], blur[m], np.linspace(0, 30, 11))
    per = [(t, c) for t in np.unique(th) for c in (0, 1) if np.sum(m & (th == t) & (cam == c)) >= 8]
    sig_c = [robust_std(np.concatenate([du[m & (th == t) & (cam == c)], dv[m & (th == t) & (cam == c)]])
                        - b_c * np.concatenate([blur[m & (th == t) & (cam == c)]] * 2)) for t, c in per]
    rbias = [float(np.median(dr[m & (th == t) & (cam == c)])) for t, c in per]
    hidden = in_frame & (vis < 0.5)
    res = dict(
        set=set_dir.name, detector=a.net or "colour", frames=len(R), hsv_median=hsv_win, hsv_per_throw=wins,
        sig_c=np.round(np.percentile(sig_c, [10, 90]), 3).tolist(), blur_c=round(b_c, 3), sig_c_mean=round(a_c, 3),
        sig_r=[round(a_r, 3)] * 2, blur_r=round(b_r, 3),
        rbias=np.round(np.percentile(rbias, [10, 90]), 3).tolist(),
        rbias_by_r_px=[[round(float(r[m & (np.digitize(r, [0, 6, 10, 15, 25, 99]) == k)].mean()), 1),
                        round(float(np.median(dr[m & (np.digitize(r, [0, 6, 10, 15, 25, 99]) == k)])), 3)]
                       for k in range(1, 6) if np.sum(m & (np.digitize(r, [0, 6, 10, 15, 25, 99]) == k)) >= 10],
        pdrop=dict(all=round(1 - float(hit[clear].mean()), 3),
                   by_r_px=rate_by(r[clear], hit[clear], np.array([0, 6, 10, 15, 25, 99])),
                   by_blur=rate_by(blur[clear], hit[clear], np.array([0, 2, 5, 10, 20, 99]))),
        p_det_hidden=round(float(hit[hidden].mean()), 3) if hidden.any() else None,
        p_det_by_visible=[[*x[:1], round(1 - x[1], 3), x[2]] for x in rate_by(vis[in_frame], hit[in_frame], np.array([0, .25, .5, .75, .9, 1.01]))],
        pout=round(float(out[in_frame].mean()), 4),
        first_lock=dict(found=round(float(fl_hit[clear].mean()), 3), false=round(float(fl_out.mean()), 4),
                        by_r_px=rate_by(r[clear], fl_hit[clear], np.array([0, 6, 10, 15, 25, 99]))),
        static_false=dict(rate=round(float(static.mean()), 4),
                          share_of_outliers=round(float(static.sum() / max(fl_out.sum(), 1)), 3)))
    what = f"learned detector {a.net}" if a.net else f"colour detector, median HSV window {hsv_win}"
    lines = [f"{what} on {set_dir.name}: {len(R)} frames of {len(det)} throws, {int(clear.sum())} clear views",
             f"{'':16s}{'measured':>24s}{'cam_env assumes':>24s}"]
    for k, meas in (("sig_c (px)", res["sig_c"]), ("blur_c (/px)", res["blur_c"]), ("sig_r (px)", res["sig_r"]),
                    ("blur_r (/px)", res["blur_r"]), ("rbias (px)", res["rbias"]), ("pdrop", res["pdrop"]["all"]),
                    ("p_det_hidden", res["p_det_hidden"]), ("pout", res["pout"])):
        lines.append(f"{k:16s}{str(meas):>24s}{str(ASSUMED[k.split()[0]]):>24s}")
    lines += [f"dropout by r_px (r, p, n): {res['pdrop']['by_r_px']}", f"dropout by blur (blur, p, n): {res['pdrop']['by_blur']}",
              f"radius bias by r_px: {res['rbias_by_r_px']}", f"detection by visible fraction (vis, p, n): {res['p_det_by_visible']}",
              f"first lock: {res['first_lock']}", f"static false detections: {res['static_false']}"]
    print("\n".join(lines))
    ev = ROOT / "runs" / "eval"
    (ev / f"detector_{name}.json").write_text(json.dumps(res, indent=1))
    (ev / f"detector_{name}.out").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
