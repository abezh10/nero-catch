"""Fit the sim arm model to a real arm_response log.

Model per joint (matches how the env drives the arm): 100 Hz joint targets -> pure delay (in 2 ms physics
steps) -> first-order command filter (time constant tau) -> MuJoCo position servo with scaled kp and kv.
Grid search per joint; score = RMS error between real and sim joint angle over that joint's segments.

    python rig/arm/fit_arm.py rig/arm/logs/<stem>
"""
import itertools, json, sys
from multiprocessing import Pool
import numpy as np, mujoco

STEM = sys.argv[1]
D = np.load(STEM + ".npy"); M = json.load(open(STEM + ".json"))
COL = {c: i for i, c in enumerate(M["columns"])}
DELAYS = [0, 4, 8, 12]                 # physics steps (2 ms each)
TAUS = [0.04, 0.055, 0.07, 0.085, 0.1, 0.12]         # s
KP_S = [2.0, 4.0, 8.0]
KV_S = [0.5, 1.0, 2.0, 4.0]


def segs_for(j):
    out = []
    for s in M["segments"]:
        if s["joint"] != j: continue
        idx = np.where(D[:, COL["seg"]] == s["index"])[0]
        t = D[idx, COL["t_host"]]; t = t - t[0]
        cmd = D[idx][:, [COL[f"cmd{k}"] for k in range(1, 8)]]
        q = D[idx, COL[f"q{j}"]]
        out.append((s["name"], t, cmd, q))
    return out


def simulate(m, d, j, t, cmd, delay, tau, kp0, kv0, kps, kvs):
    a = j - 1
    m.actuator_gainprm[a, 0] = kp0 * kps; m.actuator_biasprm[a, 1] = -kp0 * kps; m.actuator_biasprm[a, 2] = kv0 * kvs
    hold = np.array(M["hold"])
    mujoco.mj_resetData(m, d); d.qpos[:7] = hold; d.ctrl[:7] = hold; mujoco.mj_forward(m, d)
    for _ in range(300): mujoco.mj_step(m, d)
    q_ref0 = d.qpos[a]
    ticks = np.arange(0, t[-1], 0.01)
    k_idx = np.clip(np.searchsorted(t, ticks, side="right") - 1, 0, len(t) - 1)
    raw = np.repeat(cmd[k_idx], 5, axis=0)                     # command per 2 ms physics step
    raw = np.concatenate([np.repeat(raw[:1], delay, axis=0), raw])[:len(raw)]
    alpha = 1.0 if tau == 0 else 1 - np.exp(-0.002 / tau)
    f = raw[0].copy(); qs = np.empty(len(raw))
    for i in range(len(raw)):
        f += alpha * (raw[i] - f)
        d.ctrl[:7] = f; mujoco.mj_step(m, d); qs[i] = d.qpos[a]
    ts = (np.arange(len(raw)) + 1) * 0.002
    return np.interp(t, ts, qs) - q_ref0


def fit_joint(j):
    m = mujoco.MjModel.from_xml_path("models/scene_v2t.xml"); d = mujoco.MjData(m)
    a = j - 1; kp0 = m.actuator_gainprm[a, 0]; kv0 = m.actuator_biasprm[a, 2]
    S = segs_for(j); res = []
    for delay, tau, kps, kvs in [(0, 0.0, 1.0, 1.0)] + list(itertools.product(DELAYS, TAUS, KP_S, KV_S)):
        e = []
        for name, t, cmd, q in S:
            qs = simulate(m, d, j, t, cmd, delay, tau, kp0, kv0, kps, kvs)
            e.append((q - np.median(q[t < 0.25])) - qs)
        rms = float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
        res.append((rms, delay, tau, kps, kvs))
    res.sort()
    nominal = [r for r in res if r[1] == 0 and r[2] == 0 and r[3] == 1 and r[4] == 1][0]
    return j, res[0], nominal, float(kp0), float(kv0)


if __name__ == "__main__":
    with Pool(7) as p:
        out = p.map(fit_joint, range(1, 8))
    fit = {}
    print("joint | current sim RMS | best fit RMS | delay  tau    kp x  kv x  -> kp, kv")
    for j, best, nom, kp0, kv0 in out:
        rms, delay, tau, kps, kvs = best
        print(f"  J{j}  |   {nom[0]*1e3:5.1f} mrad   |  {rms*1e3:5.1f} mrad  | {delay*2:3d} ms {tau*1e3:3.0f} ms  {kps:4.1f}  {kvs:4.1f}  -> {kp0*kps:6.1f}, {kv0*kvs:6.2f}")
        fit[f"J{j}"] = {"delay_s": delay * 0.002, "tau_s": tau, "kp": kp0 * kps, "kv": kv0 * kvs, "rms_mrad": rms * 1e3,
                        "rms_nominal_mrad": nom[0] * 1e3}
    json.dump(fit, open(STEM + "_fit.json", "w"), indent=1)
    print("saved", STEM + "_fit.json")
