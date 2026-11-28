"""Feasibility: per-env catcher geometry in MJX (different tile positions per env, same model structure).
Drops a ball onto the catcher in 3 envs: (0) original tiles, (1) tiles moved 1 m away, (2) tiles shifted 2 cm up.
Checks: one jit compile for all, ball stops in env 0/2 and falls through in env 1, broadphase bounds handled."""
import time, mujoco, numpy as np, jax, jax.numpy as jp
from mujoco import mjx
m = mujoco.MjModel.from_xml_path("models/scene_e2.xml")
cup = m.body("cup").id
tiles = np.array([i for i in range(m.ngeom) if m.geom_bodyid[i] == cup and m.geom_contype[i]])
print("mujoco", mujoco.__version__, "tiles", len(tiles), "rbound field" , hasattr(m, "geom_rbound"))
mx = mjx.put_model(m)
d0 = mujoco.MjData(m); mujoco.mj_forward(m, d0)
site = d0.site_xpos[m.site("cup_center").id].copy()
ba = m.jnt_qposadr[m.joint("ball").id]
qpos = d0.qpos.copy(); qpos[ba:ba + 3] = site + np.array([0, 0, 0.005])
dx0 = mjx.put_data(m, d0).replace(qpos=jp.array(qpos), ctrl=jp.array(d0.qpos[:m.nu]) if m.nu else d0.ctrl)
gp = np.array(m.geom_pos)
variants = [gp.copy(), gp.copy(), gp.copy()]
variants[1][tiles] += np.array([1.0, 0, 0]); variants[2][tiles] += np.array([0, 0, 0.02])
GP = jp.array(np.stack(variants))

def roll(gpos):
    mm = mx.replace(geom_pos=gpos)
    def body(d, _):
        d = mjx.step(mm, d); return d, d.qpos[ba + 2]
    _, z = jax.lax.scan(body, dx0, None, length=300)
    return z
f = jax.jit(jax.vmap(roll))
t = time.time(); z = np.asarray(f(GP)); t1 = time.time() - t
t = time.time(); z2 = np.asarray(f(GP + 0.0)); t2 = time.time() - t
print(f"compile+run {t1:.1f}s, rerun {t2:.2f}s (no recompile if much faster)")
for k, name in enumerate(("original", "tiles moved away", "tiles +2 cm")):
    print(f"  {name:18s} ball z start {z[k,0]:.3f}  end {z[k,-1]:.3f}  (cup_center z {site[2]:.3f})")
