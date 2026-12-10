"""catch/shape_field.py (JAX, training) must match design/legacy/ffd.py (NumPy, design/STL export)."""
import sys
from pathlib import Path
import numpy as np, mujoco, jax.numpy as jp
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "design" / "star"), str(ROOT / "design" / "legacy")]
import ffd  # noqa: E402
from catch import shape_field as sf  # noqa: E402
m = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene_e2.xml"))
ids, pos, quat, size = sf.base_tiles(m, m.body("cup").id)
coef = ffd.random_coef(np.random.default_rng(3), amp_mm=10.0)
P, Q, S = [np.asarray(a) for a in sf.deform_tiles(jp.array(coef), jp.array(pos), jp.array(quat), jp.array(size))]
ref = ffd.deform_geoms([(f"g{i}", "box", s, p, q) for i, (p, q, s) in enumerate(zip(pos, quat, size))], ffd.Field(coef))
Pr = np.array([g[3] for g in ref]); Qr = np.array([g[4] for g in ref]); Sr = np.array([g[2] for g in ref])
dq = np.minimum(np.abs(Q - Qr).max(1), np.abs(Q + Qr).max(1))
print(f"{len(ids)} tiles | max |dpos| {np.abs(P-Pr).max()*1e6:.2f} um  max |dquat| {dq.max():.2e}  max |dsize| {np.abs(S-Sr).max()*1e6:.2f} um"
      f" | max tile move {np.linalg.norm(P-pos,axis=1).max()*1000:.1f} mm")
