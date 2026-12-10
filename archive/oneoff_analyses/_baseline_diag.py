# Why does a wider stereo baseline hurt? Tracker error vs distance-to-cup and per-camera detection rate.
import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=["."]
import jax, jax.numpy as jp, numpy as np
from catch.cam_env import CatchCamMJX, CAM_POS
for cy in (0.6, 1.5):
    kw = dict(n_cams=2, incup_latch=True, arm="fit", obs="v2", contact="stiff", tracker="magnus", spin_model="magnus", fps=60.0,
              cam_pos=(CAM_POS[0], -cy, CAM_POS[2]), cam_az=float(np.arctan2(cy, 0.9 - CAM_POS[0])))
    env = CatchCamMJX("v2t", difficulty="full", **kw)
    def episode(key):
        st = env.reset(key)
        def body(st, _):
            st = env.step(st, jp.zeros(7))
            d = st.pipeline_state
            bp = d.qpos[env.adr:env.adr+3]
            ep, _ = env._ball_now(st.info, d.time)
            c = env._cup(d)[0]
            return st, (ep - bp, jp.linalg.norm(bp - c), st.info["c_dbg"])
        _, out = jax.lax.scan(body, st, None, length=130)
        return out
    e, dist, dbg = [np.asarray(x) for x in jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(7), 256))]
    row = []
    for lo, hi in ((1.5, 2.5), (0.6, 1.5), (0.3, 0.6), (0.1, 0.3)):
        m = (dist > lo) & (dist < hi)
        E = np.linalg.norm(e, axis=-1)[m]; row.append(f"{lo}-{hi} m: med {np.median(E)*100:.1f} p90 {np.percentile(E,90)*100:.1f} p99 {np.percentile(E,99)*100:.0f} cm")
    print(f"baseline {2*cy:.1f} m | median tracker error, ball-to-cup " + " | ".join(row), flush=True)
