import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=["."]
import jax, jax.numpy as jp, numpy as np
from catch.cam_env import CatchCamMJX
d2r = np.deg2rad
CANDS = {
 "A behind arm, portrait":        dict(cam_pos=(-1.2, -0.6, 1.2), cam_az=d2r(16), cam_el=d2r(1),  cam_roll=np.pi/2),
 "B side 4.5 m, landscape":       dict(cam_pos=(2.2, -4.5, 1.4),  cam_az=d2r(90), cam_el=d2r(3),  cam_roll=0.0),
 "C side 3.5 m, landscape":       dict(cam_pos=(1.8, -3.5, 1.3),  cam_az=d2r(90), cam_el=d2r(8),  cam_roll=0.0),
 "D diagonal 45deg, landscape":   dict(cam_pos=(-0.8, -2.8, 1.3), cam_az=d2r(45), cam_el=d2r(10), cam_roll=0.0),
}
for name, kw in CANDS.items():
    env = CatchCamMJX("v2t", **kw)
    def episode(key):
        st = env.reset(key)
        def body(st, _):
            st = env.step(st, jp.zeros(7))
            d = st.pipeline_state
            bp, bv = d.qpos[env.adr:env.adr+3], d.qvel[env.vadr:env.vadr+3]
            ep, ev = env._ball_now(st.info, d.time)
            c = env._cup(d)[0]
            vis = st.info["c_dbg"][0] * st.info["c_dbg"][4]
            return st, (ep - bp, jp.linalg.norm(ev-bv), jp.linalg.norm(bp-c), st.info["c_dbg"][4], vis)
        _, out = jax.lax.scan(body, st, None, length=130)
        return out
    e, ve, dist, new, vis = [np.asarray(x) for x in jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(7), 256))]
    errs, ax = [], []
    for i in range(256):
        idx = np.where((dist[i] < 0.6) & (dist[i] > 0.3))[0]
        if len(idx): errs.append(np.linalg.norm(e[i, idx[0]])); ax.append(np.abs(e[i, idx[0]]))
    errs = np.array(errs); ax = np.array(ax)
    print(f"{name:32s} err @0.3-0.6m: median {np.median(errs)*100:4.1f} cm  p90 {np.percentile(errs,90)*100:5.1f} cm  "
          f"| median |dx|,|dy|,|dz| = {np.median(ax[:,0])*100:.1f}, {np.median(ax[:,1])*100:.1f}, {np.median(ax[:,2])*100:.1f} cm "
          f"| frames with ball detected {vis.sum()/new.sum()*100:.0f}%", flush=True)
