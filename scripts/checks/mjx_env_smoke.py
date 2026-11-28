import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import jax, jax.numpy as jp
from catch.mjx_env import CatchMJX, wrap_fresh

catcher = sys.argv[1] if len(sys.argv) > 1 else "v1"
env = wrap_fresh(CatchMJX(catcher), episode_length=260)
for n in (256, 4096):
    reset = jax.jit(env.reset); step = jax.jit(env.step)
    st = reset(jax.random.split(jax.random.PRNGKey(0), n))
    print("obs", st.obs.shape, "finite", bool(jp.all(jp.isfinite(st.obs))), flush=True)
    key = jax.random.PRNGKey(1)
    t = time.time(); st = step(st, jp.zeros((n, 7))); jax.block_until_ready(st.obs); print(f"compile {time.time()-t:.0f}s", flush=True)
    dones = caught = reached = 0.0; p0s = []
    t = time.time()
    for i in range(300):
        key, k = jax.random.split(key)
        st = step(st, jax.random.uniform(k, (n, 7), minval=-1, maxval=1))
        dones += float(st.done.sum()); caught += float(st.metrics["caught"].sum()); reached += float(st.metrics["reached"].sum())
        if i in (0, 299): p0s.append(st.pipeline_state.qpos[0, 7:10])
    jax.block_until_ready(st.obs)
    dt = time.time() - t
    print(f"[{catcher}] batch {n}: {n*300/dt:,.0f} env steps/s ({n*300*5/dt:,.0f} physics steps/s); "
          f"episodes ended {dones:.0f}, reached {reached:.0f}, caught {caught:.0f}; obs finite {bool(jp.all(jp.isfinite(st.obs)))}; "
          f"env0 ball step0 {p0s[0]} step299 {p0s[1]}", flush=True)
