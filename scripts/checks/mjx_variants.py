import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import jax, jax.numpy as jp
from catch.mjx_env import CatchMJX, wrap_fresh, wrap_fresh_light
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
variant = sys.argv[1]
if variant == "light_scan": env = wrap_fresh_light(CatchMJX("v1", unroll=False))
elif variant == "light_condim1": env = wrap_fresh_light(CatchMJX("v1", condim=1))
elif variant == "light_condim1_v2t": env = wrap_fresh_light(CatchMJX("v2t", condim=1))
elif variant == "light_unroll": env = wrap_fresh_light(CatchMJX("v1", unroll=True))
else: env = wrap_fresh(CatchMJX("v1"))
st = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), n)); act = jp.zeros((n, 7))
step = jax.jit(env.step)
t = time.time(); st = step(st, act); jax.block_until_ready(st.obs); comp = time.time() - t
t = time.time()
for _ in range(40): st = step(st, act)
jax.block_until_ready(st.obs)
print(f"{variant:14s} batch {n}: {n*40/(time.time()-t):>9,.0f} env steps/s   (compile {comp:.0f}s)", flush=True)
