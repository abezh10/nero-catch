import os; os.environ["JAX_PLATFORMS"]="cpu"
import sys; sys.path[:0]=["."]
import jax, jax.numpy as jp, numpy as np
from catch.cam_env import CatchCamMJX
env0, env1 = CatchCamMJX("v2t", difficulty="0.0", n_cams=2, incup_latch=True), CatchCamMJX("v2t", difficulty="1.0", n_cams=2, incup_latch=True)
GROUPS = {
 "ideal webcam (nothing)": [],
 "calibration error (+-1cm, +-0.15deg, focal +-0.5%)": ["c_bpos", "c_bR", "c_bf"],
 "latency 50-130 ms + timing errors (+-3 ms)": ["c_lat", "c_lat_b", "c_ro_b", "c_exp"],
 "ball-size bias (detector +-0.6px, ball +-0.8mm)": ["c_rbias", "c_rball"],
 "pixel noise, missed frames, outliers": ["c_sig_c", "c_sig_r", "c_pdrop", "c_pout"],
 "everything (full realism)": ["c_bpos", "c_bR", "c_bf", "c_lat", "c_lat_b", "c_ro_b", "c_exp", "c_rbias", "c_rball", "c_sig_c", "c_sig_r", "c_pdrop", "c_pout"],
}
for name, keys in GROUPS.items():
    def episode(key):
        st = env0.reset(key); s1 = env1.reset(key)
        info = dict(st.info)
        for k in keys: info[k] = s1.info[k]
        st = st.replace(info=info)
        def body(st, _):
            st = env0.step(st, jp.zeros(7))
            d = st.pipeline_state
            bp = d.qpos[env0.adr:env0.adr+3]
            ep, _ = env0._ball_now(st.info, d.time)
            return st, (ep - bp, bp, d.time)
        _, out = jax.lax.scan(body, st, None, length=130)
        return out
    e, bp, tt = [np.asarray(x) for x in jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(9), 256))]
    v = []
    for i in range(256):
        idx = np.where(bp[i, :, 0] < 0.35)[0]
        if not len(idx): continue
        j = np.argmin(np.abs(tt[i] - (tt[i, idx[0]] - 0.2)))
        v.append(np.linalg.norm(e[i, j]))
    print(f"{name:55s} error 200 ms before arrival: median {np.median(v)*100:4.1f} cm  p90 {np.percentile(v,90)*100:5.1f} cm", flush=True)
