import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=[".",*__import__("glob").glob("scripts/*/")]
import jax, jax.numpy as jp, numpy as np
from catch.cam_env import CatchCamMJX
from watch_policy import load_policy
from pathlib import Path
POL = load_policy(Path("runs/rl/v2t_gpu/params_000112066560.pkl"), 48, 7)
for diff in ["mixed"]:
  for lag in [0.0, 0.04]:
    env = CatchCamMJX("v2t", difficulty=diff)
    orig = env._ball_now
    env._ball_now = (lambda o, L: (lambda info, t: o(info, t - L)))(orig, lag)
    def episode(key):
        st = env.reset(key)
        def body(c, k):
            st, alive = c
            a, _ = POL(st.obs[None], k)
            st2 = env.step(st, a[0])
            return (st2, alive & (st2.done < 0.5)), (st2.metrics["caught"] * alive, st2.metrics["reached"] * alive)
        _, (c, r) = jax.lax.scan(body, (st, jp.array(True)), jax.random.split(key, 260))
        return c.sum() > 0, r.sum() > 0, st.info["c_diff"]
    c, r, d = [np.asarray(x) for x in jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(2), 384))]
    for lo, hi in [(0, .33), (.33, .67), (.67, 1.0)]:
        m = (d >= lo) & (d < hi)
        print(f"estimate shown {lag*1000:3.0f} ms old, difficulty {lo:.2f}-{hi:.2f}: caught {c[m].mean()*100:5.1f}%  reached {r[m].mean()*100:5.1f}%", flush=True)
