"""Benchmark MJX batched stepping on the GPU for a scene.

    python scripts/checks/mjx_bench.py models/scene_star.xml                      # as trained
    python scripts/checks/mjx_bench.py models/scene_star.xml --no_cup_collision   # cup tiles switched off (their cost)
"""
import argparse, time
import jax, jax.numpy as jnp, mujoco
from mujoco import mjx

ap = argparse.ArgumentParser()
ap.add_argument("scene", nargs="?", default="models/scene_v1.xml")
ap.add_argument("--no_cup_collision", action="store_true", help="disable every cup_col* geom (what the tiles cost)")
a = ap.parse_args()
model = mujoco.MjModel.from_xml_path(a.scene)
for i in range(model.ngeom):                 # as the training env (catch/mjx_env.py): only the cup and floor collide
    nm = model.geom(i).name
    if nm.endswith("_col") and not nm.startswith("cup_col"):
        model.geom_contype[i] = 0; model.geom_conaffinity[i] = 0
model.dof_frictionloss[:] = 0.0; model.geom_condim[:] = 3; model.opt.iterations, model.opt.ls_iterations = 8, 10
if a.no_cup_collision:
    off = [i for i in range(model.ngeom) if model.geom(i).name.startswith("cup_col")]
    model.geom_contype[off] = 0; model.geom_conaffinity[off] = 0
    print(f"cup collision off: {len(off)} geoms")
print("jax", jax.__version__, "devices:", jax.devices())
mx = mjx.put_model(model)
for n in (1024, 4096):
    batch = jax.vmap(lambda i: mjx.make_data(mx))(jnp.arange(n))
    step = jax.jit(jax.vmap(lambda d: mjx.step(mx, d)))
    t = time.time(); batch = step(batch); jax.block_until_ready(batch); comp = time.time() - t
    t = time.time()
    for _ in range(50): batch = step(batch)
    jax.block_until_ready(batch)
    print(f"{a.scene}: batch {n}: {n*50/(time.time()-t):,.0f} physics steps/s (compile {comp:.0f}s)", flush=True)
