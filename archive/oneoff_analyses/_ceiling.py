import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=["."]
import jax, jax.numpy as jp, numpy as np
from catch.cam_env import CatchCamMJX
for diff in ["0.0", "0.5", "1.0"]:
    env = CatchCamMJX("v2t", difficulty=diff)
    def episode(key):
        st = env.reset(key)
        def body(st, _):
            st = env.step(st, jp.zeros(7))
            d = st.pipeline_state
            bp, bv = d.qpos[env.adr:env.adr+3], d.qvel[env.vadr:env.vadr+3]
            ep, ev = env._ball_now(st.info, d.time)
            # where the tracker thinks the ball will cross the catch plane x=0.35 vs truth (from current estimate)
            return st, (ep - bp, ev - bv, bp, d.time)
        _, out = jax.lax.scan(body, st, None, length=130)
        return out
    e, ve, bp, tt = [np.asarray(x) for x in jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(9), 256))]
    # report position error at fixed lead times before the ball reaches x = 0.35 (catch plane)
    res = {k: [] for k in (0.30, 0.20, 0.10)}
    for i in range(256):
        idx = np.where(bp[i, :, 0] < 0.35)[0]
        if not len(idx): continue
        tc = tt[i, idx[0]]
        for lead in res:
            j = np.argmin(np.abs(tt[i] - (tc - lead)))
            res[lead].append(np.linalg.norm(e[i, j]))
    print(f"difficulty {diff}: tracker position error " + "  ".join(
        f"{int(l*1000)} ms before arrival: median {np.median(v)*100:.1f} cm (p90 {np.percentile(v,90)*100:.1f})" for l, v in res.items()), flush=True)
