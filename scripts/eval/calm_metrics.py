"""How calmly a policy catches: catch rate plus how much the cup moves, from a record of scripts/eval/record_catches.py.

Per throw, "entry" is the first step the ball is inside the cup (or within 6 cm of its centre), or the closest approach
if it never gets there. Everything below is measured on the cup centre from release to entry unless noted; each metric
is reported as median and 90th percentile over throws.

  path_ratio        cup path length / straight-line distance (1 = one straight move)
  path_ratio_1hz    the same after a 1 Hz low-pass (slow re-aiming that smoothing can't remove)
  settle_s          how long before entry the cup has stayed within 3 cm of its entry point (bigger = committed earlier)
  to_go_0p3_m       distance still to go 0.3 s before entry
  speed_peaks       local maxima of cup speed above 0.1 m/s (1 = one move); small ripples count too
  moves             the same, counting only peaks that stand 0.1 m/s above the dip beside them (distinct speed-ups)
  jerk_ratio        RMS jerk / that of a minimum-jerk move over the same distance and time
  rot_ratio         cup-axis rotation path / net rotation
  peak_speed        highest cup speed (m/s)
  speed_after_0p5   cup speed 0.5 s after entry, caught throws only (m/s)
  dact_rms          RMS change of the policy's action per step
  joint_path        total joint travel (rad, summed over the 7 joints): motion that cancels at the cup still counts

    python scripts/eval/calm_metrics.py runs/catch_records/star_spec3_s_r3.npz
Writes runs/eval/calm_<record name>.json and prints a table.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
MINJERK_RMS = np.sqrt(720.0)      # RMS jerk of a minimum-jerk move = sqrt(720) * distance / time^3
KEYS = ("path_ratio", "path_ratio_1hz", "settle_s", "to_go_0p3_m", "speed_peaks", "moves", "jerk_ratio", "rot_ratio",
        "peak_speed", "speed_after_0p5", "dact_rms", "joint_path")


def entry_step(rec, i):
    alive = rec["alive"][i] > 0
    d = np.where(alive, np.linalg.norm(rec["bp"][i] - rec["cup_c"][i], axis=1), np.inf)
    hit = (rec["inside"][i] | (d < 0.06)) & alive
    return int(np.argmax(hit)) if hit.any() else int(np.argmin(d))


def per_throw(rec, i, dt, b, a):
    e = entry_step(rec, i)
    if e < 10:
        return None
    c = rec["cup_c"][i, :e + 1].astype(float)
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    net = max(np.linalg.norm(c[-1] - c[0]), 0.01)
    cl = filtfilt(b, a, c, axis=0) if len(c) > 15 else c
    speed = seg / dt
    sm = np.convolve(speed, np.ones(5) / 5, mode="same")
    peaks = int(np.sum((sm[1:-1] > sm[:-2]) & (sm[1:-1] >= sm[2:]) & (sm[1:-1] > 0.1)))
    far = np.nonzero(np.linalg.norm(c - c[-1], axis=1) > 0.03)[0]
    T = e * dt
    jerk = np.diff(c, n=3, axis=0) / dt ** 3
    jerk_rms = np.sqrt(np.mean(np.sum(jerk ** 2, axis=1))) if len(jerk) else 0.0
    z = Rotation.from_quat(rec["cup_q"][i, :e + 1][:, [1, 2, 3, 0]]).as_matrix()[:, :, 2]
    ang = lambda p, q: np.arccos(np.clip(np.sum(p * q, axis=-1), -1, 1))
    rot_net = max(ang(z[0], z[-1]), np.radians(2))
    after = np.nan
    if rec["caught"][i] and e + 50 < rec["cup_c"].shape[1] and rec["alive"][i, e + 50] > 0:
        after = np.linalg.norm(rec["cup_c"][i, e + 50] - rec["cup_c"][i, e + 49]) / dt
    act = rec["act"][i, :e + 1] if "act" in rec else None
    return dict(path_ratio=seg.sum() / net,
                path_ratio_1hz=np.linalg.norm(np.diff(cl, axis=0), axis=1).sum() / net,
                settle_s=(e - (far[-1] if len(far) else 0)) * dt,
                to_go_0p3_m=np.linalg.norm(c[max(e - 30, 0)] - c[-1]),
                speed_peaks=peaks,
                moves=len(find_peaks(sm, height=0.1, prominence=0.1)[0]),
                jerk_ratio=jerk_rms / (MINJERK_RMS * net / T ** 3),
                rot_ratio=ang(z[1:], z[:-1]).sum() / rot_net,
                peak_speed=speed.max(),
                speed_after_0p5=after,
                dact_rms=np.sqrt(np.mean(np.sum(np.diff(act, axis=0) ** 2, axis=1))) if act is not None else np.nan,
                joint_path=np.abs(np.diff(rec["qpos"][i, :e + 1], axis=0)).sum() if "qpos" in rec else np.nan)


def calm_metrics(rec):
    """-> {metric: (median, p90)} plus catch rate and the miss split."""
    if "cup_c" not in rec:              # records made before 2026-12-15: cup mount instead of cup centre, no inside flag
        rec["cup_c"] = rec["cup_p"]
        rec["inside"] = (rec["alive"] > 0) & (np.linalg.norm(rec["bp"] - rec["cup_p"], axis=-1) < 0.06)
    dt = float(rec["dt"])
    b, a = butter(2, 1.0, fs=1.0 / dt)
    rows = [r for r in (per_throw(rec, i, dt, b, a) for i in range(len(rec["caught"]))) if r is not None]
    out = {}
    for k in KEYS:
        v = np.array([r[k] for r in rows], float); v = v[np.isfinite(v)]
        out[k] = (float(np.median(v)), float(np.percentile(v, 90))) if len(v) else (float("nan"), float("nan"))
    got_in = rec["inside"].any(axis=1)
    out.update(catch=float(np.mean(rec["caught"])), bounced_out=float(np.mean(got_in & ~rec["caught"])),
               never_in=float(np.mean(~got_in)), n=int(len(rec["caught"])))
    return out


def table(name, m):
    lines = [f"{name}: catch {m['catch'] * 100:.1f}% of {m['n']} (bounced out {m['bounced_out'] * 100:.1f}%, "
             f"never in {m['never_in'] * 100:.1f}%)"]
    lines += [f"  {k:16s} median {m[k][0]:8.3f}   p90 {m[k][1]:8.3f}" for k in KEYS]
    return "\n".join(lines)


def main():
    path = Path(sys.argv[1])
    rec = dict(np.load(path))
    m = calm_metrics(rec)
    m.update(record=str(path.relative_to(ROOT)) if path.is_absolute() else str(path), policy=str(rec["policy"]),
             seed=int(rec["seed"]) if "seed" in rec else None, env=str(rec.get("env", "")))
    print(table(path.stem, m))
    out = ROOT / "runs" / "eval" / f"calm_{path.stem}.json"
    out.write_text(json.dumps(m, indent=1))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
