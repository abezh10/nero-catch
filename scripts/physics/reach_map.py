"""Which catch points can the arm reach with the cup opening facing the incoming ball?"""
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path[:0] = [str(d) for d in (ROOT / "scripts").iterdir() if d.is_dir()]
from catch.throws import ThrowConfig, sample_throw  # noqa: E402
from throw_preview import ik_restarts  # noqa: E402

model = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene.xml")); data = mujoco.MjData(model)
rng = np.random.default_rng(1)
cfg = ThrowConfig(target_x=(0.15, 0.70), target_y=(-0.4, 0.4), target_z=(0.30, 1.10))
q_ready = np.array([0, -0.879, 0, 0.381, 0, 0, -0.146])
pts, ok = [], []
for _ in range(600):
    th = sample_throw(rng, cfg)
    axis = -th["v_arrive"] / np.linalg.norm(th["v_arrive"])
    q, ep, ea = ik_restarts(model, data, q_ready, th["target"], axis, rng)
    pts.append(th["target"]); ok.append(ep < 0.005 and ea < 10)
pts, ok = np.array(pts), np.array(ok)
r = np.linalg.norm(pts[:, :2], axis=1)
print("reach rate by horizontal distance from base (m) x height (m):")
zb = [0.3, 0.5, 0.7, 0.9, 1.1]; rb = [0.1, 0.3, 0.45, 0.6, 0.8]
print("        " + "  ".join(f"z{zb[i]:.1f}-{zb[i+1]:.1f}" for i in range(len(zb) - 1)))
for i in range(len(rb) - 1):
    row = []
    for j in range(len(zb) - 1):
        m = (r >= rb[i]) & (r < rb[i + 1]) & (pts[:, 2] >= zb[j]) & (pts[:, 2] < zb[j + 1])
        row.append(f"{ok[m].mean()*100:5.0f}% (n={m.sum():2d})" if m.sum() else "     -       ")
    print(f"r{rb[i]:.2f}-{rb[i+1]:.2f} " + " ".join(row))
