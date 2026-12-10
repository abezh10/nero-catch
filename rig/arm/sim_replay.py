"""Replay an arm_response log's commands in MuJoCo (100 Hz targets, 2 ms physics) and save the sim joint traces
alongside, so analyze.py can score real and sim the same way."""
import json, sys, numpy as np, mujoco
stem, out = sys.argv[1], sys.argv[2]
D = np.load(stem + ".npy"); M = json.load(open(stem + ".json"))
col = {c: i for i, c in enumerate(M["columns"])}
m = mujoco.MjModel.from_xml_path("models/scene_v2t.xml"); d = mujoco.MjData(m)
t = D[:, col["t_host"]]; seg = D[:, col["seg"]]
cmd = D[:, [col[f"cmd{k}"] for k in range(1, 8)]]
S = D.copy()
for s in M["segments"]:
    idx = np.where(seg == s["index"])[0]
    if len(idx) == 0: continue
    tt = t[idx] - t[idx][0]
    hold = np.array(M["hold"])
    mujoco.mj_resetData(m, d); d.qpos[:7] = hold; d.ctrl[:7] = hold; mujoco.mj_forward(m, d)
    for _ in range(300): mujoco.mj_step(m, d)        # settle under gravity
    q0 = d.qpos[:7].copy()
    # command at 100 Hz: the logged command value at each 10 ms tick
    T = tt[-1]; ticks = np.arange(0, T, 0.01); sim_t, sim_q = [], []
    for tk in ticks:
        k = np.searchsorted(tt, tk, side="right") - 1
        d.ctrl[:7] = cmd[idx[max(k, 0)]]
        for _ in range(5):
            mujoco.mj_step(m, d); sim_t.append(d.time); sim_q.append(d.qpos[:7].copy())
    sim_t = np.array(sim_t) - 0.0; sim_q = np.array(sim_q); sim_t -= sim_t[0] - 0.002
    for k in range(7):
        S[idx, col[f"q{k+1}"]] = np.interp(tt, sim_t, sim_q[:, k])
np.save(out + ".npy", S); json.dump(M, open(out + ".json", "w"))
print("saved sim replay to", out)
