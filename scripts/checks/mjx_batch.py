import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import jax, jax.numpy as jp
from catch.mjx_env import CatchMJX, wrap_fresh
catcher = sys.argv[1] if len(sys.argv) > 1 else "v1"
env = wrap_fresh(CatchMJX(catcher))
step = jax.jit(env.step)
for n in (1024, 2048, 4096, 8192):
    st = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), n)); act = jp.zeros((n, 7))
    st = step(st, act); jax.block_until_ready(st.obs)
    t = time.time()
    for _ in range(40): st = step(st, act)
    jax.block_until_ready(st.obs)
    print(f"[{catcher}] wrapped batch {n:5d}: {n*40/(time.time()-t):>8,.0f} env steps/s", flush=True)
