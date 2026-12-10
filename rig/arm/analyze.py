"""Per-joint response from an arm_response log: step delay/rise/overshoot, ramp lag, chirp delay and gain."""
import json, sys, numpy as np
stem = sys.argv[1]
D = np.load(stem + ".npy"); M = json.load(open(stem + ".json"))
col = {c: i for i, c in enumerate(M["columns"])}
t = D[:, col["t_host"]]
print(f"{len(D)} frames over {t[-1]-t[0]:.1f} s; frame spacing median {np.median(np.diff(t))*1e3:.1f} ms")
rows = {}
for s in M["segments"]:
    j = s["joint"]; m = D[:, col["seg"]] == s["index"]
    tt = t[m] - t[m][0]; q = D[m, col[f"q{j}"]]; c = D[m, col[f"cmd{j}"]]
    c0 = c[0]; q0 = np.median(q[tt < 0.25]); r = rows.setdefault(j, {"ss": [], "dead": [], "t63": [], "rise": [], "ov": [], "ramp": [], "cd": [], "gain": []})
    r["ss"].append((q0 - c0) * 1e3)
    if "step" in s["name"]:
        k = np.argmax(np.abs(c - c0) > 1e-4); A = c[k] - c0; fr = (q - q0) / A; tc = tt[k]
        def cross(f):
            idx = np.where(fr[k:] >= f)[0]; return np.nan if len(idx) == 0 else (tt[k + idx[0]] - tc) * 1e3
        r["dead"].append(cross(0.05)); r["t63"].append(cross(0.63)); r["rise"].append(cross(0.9) - cross(0.1))
        r["ov"].append((fr[k:k + int(0.8 / 0.005)].max() - 1) * 100)
    elif "ramp" in s["name"]:
        v = np.gradient(c, tt); mv = np.abs(v) > 0.5 * np.abs(v).max()
        mv[:np.argmax(mv) + 10] = False                       # skip the start of each ramp
        if mv.any(): r["ramp"].append(np.median(np.abs(c - q)[mv]) / np.median(np.abs(v[mv])) * 1e3)   # lag in ms
    else:
        tu = np.arange(0.3, tt[-1] - 0.8, 0.001); cu = np.interp(tu, tt, c - c0); qu = np.interp(tu, tt, q - q0)
        lags = np.arange(0, 200); err = [np.mean((cu[:len(cu) - L] - qu[L:]) ** 2) for L in lags]
        L = int(np.argmin(err)); r["cd"].append(L)
        r["gain"].append(np.std(qu[L:]) / np.std(cu[:len(cu) - L]))
f = lambda x: f"{np.nanmean(x):6.0f}" if len(x) else "     -"
print("joint | static offset (mrad) | step: delay(5%)  t63  10-90%  overshoot | ramp lag | chirp best-fit delay, amplitude ratio")
for j, r in sorted(rows.items()):
    print(f"  J{j}  | {np.mean(r['ss']):+6.2f}             |   {f(r['dead'])} ms {f(r['t63'])} {f(r['rise'])}  {np.nanmean(r['ov']):+5.1f}%   | {f(r['ramp'])} ms | {f(r['cd'])} ms, {np.mean(r['gain']):.2f}")

# top-speed test summary
sp = [s for s in M["segments"] if "speed" in s["name"]]
if sp:
    print("\ntop-speed test: peak joint speed (motor velocity feedback) and peak acceleration per step size")
    res = {}
    for s in sp:
        j = s["joint"]; m = D[:, col["seg"]] == s["index"]
        tt = t[m]; v = D[m, col[f"m{j}_vel"]]; q = D[m, col[f"q{j}"]]
        vq = np.gradient(q, tt)
        acc = np.gradient(np.convolve(vq, np.ones(5) / 5, mode="same"), tt)
        A = abs(float(s["name"].split("speed")[1]))
        r = res.setdefault(j, {})
        r.setdefault(A, []).append((np.nanmax(np.abs(v)), np.max(np.abs(vq)), np.percentile(np.abs(acc), 99)))
    for j, r in sorted(res.items()):
        print(f"  J{j}: " + "   ".join(f"{A:.2f} rad: {np.mean([x[0] for x in v]):4.2f} rad/s (angle-derived {np.mean([x[1] for x in v]):4.2f}), acc {np.mean([x[2] for x in v]):5.1f} rad/s^2" for A, v in sorted(r.items())))
