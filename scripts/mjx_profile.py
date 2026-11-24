import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax, jax.numpy as jp
from mujoco import mjx
from brax.envs.wrappers import training as bw
from catch.mjx_env import CatchMJX, wrap_fresh

n = 4096
base_env = CatchMJX("v1")
def bench(name, fn, st, act, iters=60):
    fn = jax.jit(fn); out = fn(st, act); jax.block_until_ready(out)
    t = time.time()
    for _ in range(iters): out = fn(out if not isinstance(out, tuple) else st, act)
    jax.block_until_ready(out); dt = time.time() - t
    print(f"{name:40s} {n*iters/dt:>10,.0f} calls/s", flush=True)

keys = jax.random.split(jax.random.PRNGKey(0), n)
st = jax.jit(jax.vmap(base_env.reset))(keys)
act = jp.zeros((n, 7))
bench("raw mjx.step x1 (vmapped)", lambda s, a: s.replace(pipeline_state=jax.vmap(lambda d: mjx.step(base_env.mx, d))(s.pipeline_state)), st, act)
bench("CatchMJX.step (5 substeps)", jax.vmap(base_env.step), st, act)
bench("CatchMJX.reset", lambda s, a: jax.vmap(base_env.reset)(keys), st, act)
fresh = wrap_fresh(base_env)
st2 = jax.jit(fresh.reset)(keys)
bench("wrapped step (incl. fresh reset)", fresh.step, st2, act)
