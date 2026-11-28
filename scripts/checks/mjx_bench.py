"""Benchmark MJX batched stepping on the GPU for a scene."""
import sys, time
from pathlib import Path
import jax, jax.numpy as jnp, mujoco
from mujoco import mjx
scene = sys.argv[1] if len(sys.argv) > 1 else "models/scene_v1.xml"
model = mujoco.MjModel.from_xml_path(scene)
print("jax", jax.__version__, "devices:", jax.devices())
mx = mjx.put_model(model)
for n in (1024, 4096):
    batch = jax.vmap(lambda i: mjx.make_data(mx))(jnp.arange(n))
    step = jax.jit(jax.vmap(lambda d: mjx.step(mx, d)))
    t = time.time(); batch = step(batch); jax.block_until_ready(batch); comp = time.time() - t
    t = time.time()
    for _ in range(50): batch = step(batch)
    jax.block_until_ready(batch)
    print(f"{scene}: batch {n}: {n*50/(time.time()-t):,.0f} physics steps/s (compile {comp:.0f}s)", flush=True)
