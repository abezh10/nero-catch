"""Check the scene loads and steps in MJX (GPU engine); also times batched stepping on whatever device JAX has."""
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

model = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1] / "models/scene.xml"))
print("device:", jax.devices()[0])
mx = mjx.put_model(model)
dx = mjx.make_data(mx)
print("mjx.put_model OK; ncon slots:", dx.contact.dist.shape if hasattr(dx, "contact") else "n/a")
step = jax.jit(mjx.step)
dx = step(mx, dx); jax.block_until_ready(dx)
print("single jit step OK, ball z =", float(dx.qpos[model.joint("ball").qposadr[0] + 2]))
for n in (64, 256):
    batch = jax.vmap(lambda _: mjx.make_data(mx))(jnp.arange(n))
    vstep = jax.jit(jax.vmap(mjx.step, in_axes=(None, 0)))
    batch = vstep(mx, batch); jax.block_until_ready(batch)
    t = time.time()
    for _ in range(20):
        batch = vstep(mx, batch)
    jax.block_until_ready(batch)
    sps = n * 20 / (time.time() - t)
    print(f"batch {n:4d}: {sps:,.0f} physics steps/s")
