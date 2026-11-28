"""Sanity check of hood_gen against the real v3 STL: geometry overlay + scripted catch score (stiff contact)."""
import sys, json, time
from pathlib import Path
import numpy as np, trimesh, mujoco
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hood_gen as hg
from hood_gen import hc
from objective import score_scene
p = hc.Params()
t = time.time(); scene, info = hg.write_scene(p, "hood_default"); print("default:", info, f"{time.time()-t:.1f}s")
p2 = hc.Params(opening_top_at=0.98, opening_top_corner=10.0)   # window cut to the very top: no roof over the opening
scene2, info2 = hg.write_scene(p2, "hood_noroof"); print("no-roof:", info2)
m = mujoco.MjModel.from_xml_path(str(scene)); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
cb = m.body("cup").id
P = np.array([m.geom_pos[i] for i in range(m.ngeom) if m.geom_bodyid[i] == cb and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX]) * 1000
stl = trimesh.load(hg.ROOT / "assets/catcher/catcher_v3.stl")
fig, ax = plt.subplots(1, 2, figsize=(12, 7))
for k, (nrm, ij, lab) in enumerate([([0, 1, 0], (0, 2), "XZ"), ([1, 0, 0], (1, 2), "YZ")]):
    s = stl.section(plane_origin=[0, 0, 0], plane_normal=nrm)
    for e in s.discrete: ax[k].plot(e[:, ij[0]] * 1000, e[:, ij[1]] * 1000, "k-", lw=.8)
    sel = np.abs(P[:, 1 - ij[0] if ij[0] == 0 else 0]) < 6 if True else None
    sel = np.abs(P[:, 1]) < 8 if lab == "XZ" else np.abs(P[:, 0]) < 8
    ax[k].plot(P[sel, ij[0]], P[sel, ij[1]], "r.", ms=4)
    ax[k].axhline(info["rest_mm"], color="g", lw=.6); ax[k].set_aspect("equal"); ax[k].set_title(f"v3 STL (black) vs generated tiles (red) {lab}")
plt.savefig(Path(__file__).parent / "figures" / "hood_check.png", dpi=70)
for sc, lab in [(hg.ROOT / "models/scene_v3.xml", "real v3 STL (k-means tiles)"), (scene, "generated default"), (scene2, "generated no-roof")]:
    t = time.time()
    s, res = score_scene(sc, n=30, tilts=(0, 20, 40, 60), aims=(-15, 0, 15), err=1.5, k_best=3, contact="stiff")
    print(f"{lab:28s} score(top3) {s:.3f}   per tilt/aim: " + " ".join(f"{k[0]:g}/{k[1]:g}:{v[0]}" for k, v in res.items()) + f"   [{time.time()-t:.0f}s]", flush=True)
